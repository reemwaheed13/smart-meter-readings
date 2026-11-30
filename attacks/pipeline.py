"""Both attacks on a list of recordings, one recording at a time:
python -m attacks.pipeline --recordings-dir DIR --out ATTACK_OUT --aux-cache AUX_CACHE

Per recording: TS-Inverse (attacks.ts_inverse), then the learned inverter (attacks.learned_inverter), each in
its own process, both on the SAME aux set (attacks/aux_gradients.py, built in AUX_CACHE by the first attack and
reused by the second). An attack whose outputs already exist with the current settings is skipped without
starting a process (ts_inverse.completed / learned_inverter.completed). The recording's aux set is deleted only
once BOTH attacks on it are finished, so the Drive holds about one set at a time; after a failure it stays, and a
re-run reuses it and runs only the attack that is missing.

Device: --device auto (default) = cuda if available, else cpu (aux_gradients.attack_device); both attacks get the
same one, and each records it in its .json. A finished output is skipped on any device; the aux set is keyed by the
device, so a set made on CPU is not reused by a GPU attack (it is rebuilt from the same seed).

The learned inverter's same-date priors need the attacker pool's daily means (eval.baseline). The subprocesses
share them through a file in AUX_CACHE (SMART_METER_BASELINE_CACHE), so they are computed once per run, not once per
recording; drop_aux leaves that file alone.

Faster options (the attack itself is unchanged; README, "Attack speed"):
  --batched       TS-Inverse through attacks/ts_inverse_batch.py: a recording's houses in one optimisation.
  --workers W     W TS-Inverse worker processes on the one GPU (each its own disjoint recordings, batched; level-3
                  recordings with the same n batched together) plus one more process that, recording by recording,
                  builds the aux set, trains the inversion model (TS-Inverse's workers wait for it) and runs the
                  learned inverter, so the trainings overlap with the attacks. The aux set is dropped once the
                  inversion model and the learned inverter are both done (TS-Inverse needs only the inversion model).
  --trainers K    K trainer processes instead of 1 (the recordings in the trainer order dealt out in turn). Every
                  seed depends only on the recording, never on the process, so the outputs are the same with 1 or K
                  trainers (tests/test_grid.py). The full grid keeps K = 1 unless that test passes on the runtime.
  --shard i --num-shards N   only this shard's recordings (shard_recordings: recording j of the name-sorted list
                  goes to shard j % N), so N Colab accounts can share one Drive folder: each writes only its own
                  recordings' files (and its own aux cache). eval.score_all refuses to score until every shard is in.
  --timing-dir D  the trainer writes D/<recording>.json per recording: aux-set, inversion-model and learned-inverter
                  wall seconds (the full grid's per-recording log, eval.grid).

Used by notebooks/attack_ts_inverse.ipynb (every recording in the grid's recordings/) and by the level-1 gate
(eval.gate_level1, its 27 recordings).
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from attacks import aux_gradients, learned_inverter, ts_inverse
from eval import baseline

_REPO_ROOT = Path(__file__).resolve().parent.parent

# (name in the output file, module), in the order they run
ATTACKS = (("tsinverse", "attacks.ts_inverse"), ("inverter", "attacks.learned_inverter"))


def output_path(recording: str | Path, out: str | Path, attack: str) -> Path:
    """OUT/<recording stem>__<attack>.pt, where eval.score_all looks for it."""
    return (ts_inverse.output_paths(recording, out)[0] if attack == "tsinverse"
            else learned_inverter.output_paths(recording, out)[0])


def attack_done(recording: str | Path, out: str | Path, attack: str) -> bool:
    """True if `attack`'s outputs on `recording` exist in `out` with the settings in config.yaml."""
    if attack == "tsinverse":
        s = ts_inverse.load_settings()
        return ts_inverse.completed(recording, out, s, bool(s["inversion_model"]["enabled"])) is not None
    if attack == "inverter":
        return learned_inverter.completed(recording, out, learned_inverter.load_settings()) is not None
    raise ValueError(f"unknown attack {attack!r}")


def drop_aux(recording: str | Path, aux_cache: str | Path) -> list[Path]:
    """Delete the recording's aux set(s) from aux_cache; returns the deleted files."""
    stem, d = Path(recording).stem, Path(aux_cache)
    gone = sorted(d.glob(f"{stem}__aux_*.pt")) if d.exists() else []
    for f in gone:
        f.unlink()
    return gone


def shard_recordings(recordings: list, shard: int = 0, num_shards: int = 1) -> list[Path]:
    """This shard's recordings: recording j of the list sorted by file name goes to shard j % num_shards. The N
    shards are disjoint and together cover every recording exactly once; the split depends only on the names."""
    if num_shards < 1 or not 0 <= shard < num_shards:
        raise ValueError(f"need 0 <= shard < num_shards, got shard {shard}, num_shards {num_shards}")
    ordered = sorted((Path(p) for p in recordings), key=lambda p: p.name)
    if len({p.name for p in ordered}) != len(ordered):
        raise ValueError("two recordings have the same file name")
    return [p for j, p in enumerate(ordered) if j % num_shards == shard]


def shard_aux_cache(aux_cache: str | Path, shard: int = 0, num_shards: int = 1) -> Path:
    """The shard's own aux cache (the folder itself when there is one shard), so shards never write the same file."""
    return Path(aux_cache) if num_shards == 1 else Path(aux_cache) / f"shard{shard}of{num_shards}"


_NAME = re.compile(r"^L(\d)_eps[^_]+_n(\d+)_nb(\d+)_r(\d+)$")


def level_and_n(recording: str | Path) -> tuple[int, int]:
    """(level, n) from a recording name L{level}_eps{eps}_n{n}_nb{k}_r{round}.pt."""
    m = _NAME.match(Path(recording).stem)
    if not m:
        raise ValueError(f"not a recording name: {Path(recording).name}")
    return int(m.group(1)), int(m.group(2))


def assign_workers(recordings: list, workers: int, max_batch: int = 0,
                   cost: Callable[[list[Path]], float] | None = None) -> list[list[Path]]:
    """Split TS-Inverse's recordings over `workers` processes, deterministically and disjointly. Units: each level-1
    or level-2 recording (one batch of its houses, ~20,000 steps), and the level-3 recordings grouped by n in chunks
    of max_batch (0: all of one n; one batch, 20,000 * n steps). Largest units first, each to the least-loaded worker
    (ties: the lowest index). Each worker's list keeps the name order. cost(unit's recordings) estimates a unit's
    time (default: 1 per level-1/2 recording, n per level-3 batch); it only changes which worker runs which unit,
    never what a batch holds."""
    units = []
    l3 = {}
    for p in sorted((Path(r) for r in recordings), key=lambda p: p.name):
        level, n = level_and_n(p)
        if level == 3:
            l3.setdefault(n, []).append(p)
        else:
            units.append((1, [p]))
    for n, ps in sorted(l3.items()):
        size = max_batch if max_batch and max_batch > 0 else len(ps)
        units += [(n, ps[i:i + size]) for i in range(0, len(ps), size)]
    if cost is not None:
        units = [(float(cost(ps)), ps) for _, ps in units]
    load, out = [0] * workers, [[] for _ in range(workers)]
    for cost, ps in sorted(units, key=lambda u: (-u[0], u[1][0].name)):
        k = min(range(workers), key=lambda i: (load[i], i))
        load[k] += cost
        out[k] += ps
    return [sorted(ps, key=lambda p: p.name) for ps in out]


def ts_args(batched: bool = False, cuda_graphs: bool = False, max_batch: int = 0) -> list[str]:
    """Extra attacks.ts_inverse flags for the batched path."""
    if not batched:
        if cuda_graphs or max_batch:
            raise ValueError("cuda_graphs and max_batch need batched")
        return []
    return ["--batched"] + (["--cuda-graphs"] if cuda_graphs else []) + (["--max-batch", str(max_batch)] if max_batch else [])


def child_env(aux_cache: str | Path) -> dict:
    """The attack processes' environment: the shared daily-means cache, unbuffered output, the repository importable.
    They run in the current directory, so they read the same config.yaml as this process (common.load_config looks
    there first, then in the repository)."""
    pypath = os.pathsep.join(x for x in (str(_REPO_ROOT), os.environ.get("PYTHONPATH", "")) if x)
    return {**os.environ, baseline.CACHE_ENV: str(aux_cache), "PYTHONUNBUFFERED": "1", "PYTHONPATH": pypath}


def run_subprocess(attack: str, recording: str | Path, out: str | Path, aux_cache: str | Path,
                   device: str = "auto", ts_flags: list[str] | tuple = ()) -> bool:
    """One attack on one recording in its own process; prints its last progress line, or its tail on failure.
    ts_flags: extra attacks.ts_inverse flags (ts_args), TS-Inverse only."""
    module = dict(ATTACKS)[attack]
    t0 = time.time()
    extra = list(ts_flags) if attack == "tsinverse" else []
    r = subprocess.run([sys.executable, "-m", module, "--recording", str(recording), "--out", str(out),
                        "--aux-cache", str(aux_cache), "--device", device, *extra], cwd=os.getcwd(),
                       capture_output=True, text=True, env=child_env(aux_cache))
    last = [line for line in r.stdout.splitlines() if line.startswith("[")][-1:]
    print(f"    {attack:10s} {time.time() - t0:6.0f}s " + (last[0] if last else ""), flush=True)
    if r.returncode:
        print("    !!! FAILED:\n" + "\n".join((r.stdout + r.stderr).strip().splitlines()[-15:]), flush=True)
    return r.returncode == 0


Runner = Callable[..., bool]   # (attack, recording, out, aux_cache, device) -> success


def attack_all(recordings: list, out: str | Path, aux_cache: str | Path, runner: Runner | None = None,
               device: str | None = "auto", batched: bool = False, cuda_graphs: bool = False, max_batch: int = 0,
               workers: int = 0) -> dict:
    """Both attacks on every recording (skipping finished ones) on `device` (auto: cuda if available); drops
    each recording's aux set once both are finished. batched: TS-Inverse's batched path; workers > 0: the
    parallel layout (attack_parallel, always batched).
    Returns {"failed": {attack: [recording names]}, "ran": [(name, attack)], "skipped": [...], "device": str}."""
    if workers and workers > 0:
        if runner is not None:
            raise ValueError("workers > 0 runs its own processes; no runner")
        return attack_parallel(recordings, out, aux_cache, device, workers, cuda_graphs, max_batch)
    if runner is None:
        runner = functools.partial(run_subprocess, ts_flags=ts_args(batched, cuda_graphs, max_batch))
    dname = aux_gradients.device_name(aux_gradients.attack_device(device))
    print(f"attack device: {dname}", flush=True)
    failed = {a: [] for a, _ in ATTACKS}
    ran, skipped = [], []
    for i, p in enumerate(recordings, 1):
        p = Path(p)
        print(f"[{i}/{len(recordings)}] {p.name}", flush=True)
        ok = {}
        for attack, _ in ATTACKS:
            if attack_done(p, out, attack):
                print(f"    {attack:10s} done, skipping", flush=True)
                skipped.append((p.name, attack))
                ok[attack] = True
                continue
            ran.append((p.name, attack))
            ok[attack] = runner(attack, p, out, aux_cache, dname) and attack_done(p, out, attack)
            if not ok[attack]:
                failed[attack].append(p.name)
        if all(ok.values()):
            drop_aux(p, aux_cache)
    print("failed: " + " | ".join(f"{a} {failed[a] or 'none'}" for a, _ in ATTACKS), flush=True)
    return {"failed": failed, "ran": ran, "skipped": skipped, "device": dname}


# --------------------------------------------------------------------------- parallel: W TS-Inverse workers + 1 trainer

def inversion_ready(recording: str | Path, out: str | Path, device: str) -> bool:
    """True if TS-Inverse needs nothing more from the aux set: its outputs are finished, it uses no inversion model,
    or the recording's inversion-model part exists with the current settings on `device`."""
    s = ts_inverse.load_settings()
    use_inv = bool(s["inversion_model"]["enabled"])
    if not use_inv or ts_inverse.completed(recording, out, s, use_inv) is not None:
        return True
    fp = {**ts_inverse.fingerprint(s, use_inv), "device": device}
    ip = ts_inverse.output_paths(recording, out)[2] / "inversion_model.pt"
    return ts_inverse._load_part(ip, json.loads(json.dumps(fp, sort_keys=True))) is not None


def build_aux(recording: str | Path, aux_cache: str | Path, device: str, sizes: list[int]) -> bool:
    """Build (or find) the recording's aux set(s) in aux_cache, of each size in `sizes`: exactly what ts_inverse.prepare
    and learned_inverter.attack_recording would build there (aux_gradients.cached_aux_samples, same key and seed), done
    up front only so its time is logged apart from the trainings. True if it was loaded from the cache."""
    from attacks.recording import load_recording
    rec = load_recording(recording)
    dev = aux_gradients.attack_device(device)
    hit = True
    for S in sorted(set(sizes)):
        *_, info = aux_gradients.cached_aux_samples(rec, Path(recording), S, aux_cache, dev)
        hit = hit and info["from_cache"]
    return hit


def _write_timing(timing_dir: str | Path | None, recording: Path, t: dict) -> None:
    if timing_dir is None:
        return
    d = Path(timing_dir)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"{recording.stem}.json.tmp"
    tmp.write_text(json.dumps(t, indent=1))
    tmp.replace(d / f"{recording.stem}.json")


def prep_worker(recordings: list, out: str | Path, aux_cache: str | Path, device: str = "auto",
                runner: Runner = run_subprocess, timing_dir: str | Path | None = None) -> int:
    """The trainer of the parallel layout, recording by recording in the order given: the recording's aux set
    (build_aux), TS-Inverse's inversion model (ts_inverse.prepare, which saves the inversion-model part its attack
    worker waits for), then the learned inverter (its own process, on the same aux set); the aux set is dropped once
    both are done. With timing_dir, the wall seconds of the three go to timing_dir/<recording>.json. Returns the
    number of recordings with a failure."""
    os.environ[baseline.CACHE_ENV] = str(aux_cache)
    dname = aux_gradients.device_name(aux_gradients.attack_device(device))
    s = ts_inverse.load_settings()
    use_inv = bool(s["inversion_model"]["enabled"])
    inv_S = int(learned_inverter.load_settings()["aux_samples"])
    failures = 0
    for i, p in enumerate(recordings, 1):
        p = Path(p)
        print(f"[{i}/{len(recordings)}] {p.name}", flush=True)
        ok = True
        t = {"recording": p.name, "device": dname, "aux_s": None, "aux_from_cache": None,
             "inversion_model_s": None, "inverter_s": None}
        need_inv, need_inverter = not inversion_ready(p, out, dname), not attack_done(p, out, "inverter")
        sizes = ([int(s["aux_samples"])] if need_inv and use_inv else []) + ([inv_S] if need_inverter else [])
        if sizes:
            try:
                t0 = time.time()
                t["aux_from_cache"] = build_aux(p, aux_cache, dname, sizes)
                t["aux_s"] = time.time() - t0
                print(f"    aux set         {t['aux_s']:6.0f}s" + (" (cached)" if t["aux_from_cache"] else ""),
                      flush=True)
            except Exception as e:
                print(f"    !!! aux set FAILED: {type(e).__name__}: {e}", flush=True)
                ok = False
        if need_inv:                             # each part is tried on its own, as before
            try:
                t0 = time.time()
                ts_inverse.prepare(p, out, s, use_inv, aux_cache, dname)
                t["inversion_model_s"] = time.time() - t0
                print(f"    inversion model {t['inversion_model_s']:6.0f}s", flush=True)
            except Exception as e:
                print(f"    !!! inversion model FAILED: {type(e).__name__}: {e}", flush=True)
                ok = False
        if need_inverter:
            t0 = time.time()
            ok = runner("inverter", p, out, aux_cache, dname) and attack_done(p, out, "inverter") and ok
            t["inverter_s"] = time.time() - t0
        if attack_done(p, out, "inverter") and inversion_ready(p, out, dname):
            drop_aux(p, aux_cache)
        if sizes or need_inv or need_inverter:
            _write_timing(timing_dir, p, t)
        failures += not ok
    return failures


def _stream(proc: subprocess.Popen, tag: str) -> threading.Thread:
    def pump():
        for line in proc.stdout:
            print(f"  [{tag}] {line}", end="", flush=True)
    th = threading.Thread(target=pump, daemon=True)
    th.start()
    return th


def attack_parallel(recordings: list, out: str | Path, aux_cache: str | Path, device: str | None = "auto",
                    workers: int = 2, cuda_graphs: bool = False, max_batch: int = 0, poll_s: float = 5.0,
                    trainers: int = 1, on_poll: Callable[[], None] | None = None,
                    timing_dir: str | Path | None = None,
                    worker_cost: Callable[[list[Path]], float] | None = None) -> dict:
    """Both attacks on every recording with `workers` TS-Inverse processes (batched, disjoint recordings:
    assign_workers, with worker_cost) and `trainers` trainer processes (prep_worker; the trainer order dealt out in
    turn), all on `device`. A TS-Inverse worker waits for each recording's inversion model; once every trainer has
    exited it stops waiting (a recording whose inversion model failed fails, the others go on). on_poll() is called
    every poll_s seconds while the processes run, and once at the end (eval.grid publishes finished outputs there).
    Same return value as attack_all, plus "workers" and "trainers": the recording names per process."""
    if workers < 1 or trainers < 1:
        raise ValueError("workers and trainers must be >= 1")
    dname = aux_gradients.device_name(aux_gradients.attack_device(device))
    recordings = [Path(p) for p in recordings]
    print(f"attack device: {dname}, {workers} TS-Inverse worker(s) + {trainers} trainer(s)", flush=True)
    todo = {a: [p for p in recordings if not attack_done(p, out, a)] for a, _ in ATTACKS}
    skipped = [(p.name, a) for a, _ in ATTACKS for p in recordings if p not in todo[a]]
    ran = [(p.name, a) for a, _ in ATTACKS for p in todo[a]]
    groups = [g for g in assign_workers(todo["tsinverse"], workers, max_batch, worker_cost) if g]
    # The trainer goes through the workers' recordings in the order they need them, then the inverter-only ones.
    order, seen = [], set()
    for i in range(max((len(g) for g in groups), default=0)):
        for g in groups:
            if i < len(g) and g[i] not in seen:
                order.append(g[i])
                seen.add(g[i])
    order += [p for p in todo["inverter"] if p not in seen]
    Path(aux_cache).mkdir(parents=True, exist_ok=True)
    sentinel = Path(aux_cache) / f"_trainer_finished_{os.getpid()}_{time.time_ns()}"
    env, cwd = child_env(aux_cache), os.getcwd()
    procs, threads, trainer_procs = [], [], []
    shares = [s for s in (order[t::trainers] for t in range(trainers)) if s]
    for t, share in enumerate(shares):
        cmd = [sys.executable, "-u", "-m", "attacks.pipeline", "--prep-worker", "--recordings", *map(str, share),
               "--out", str(out), "--aux-cache", str(aux_cache), "--device", dname,
               *(["--timing-dir", str(timing_dir)] if timing_dir is not None else [])]
        tr = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1)
        trainer_procs.append(tr)
        threads.append(_stream(tr, "trainer" if len(shares) == 1 else f"trainer {t}"))
    for k, g in enumerate(groups):
        cmd = [sys.executable, "-u", "-m", "attacks.ts_inverse", "--recording", *map(str, g), "--out", str(out),
               "--aux-cache", str(aux_cache), "--device", dname, *ts_args(True, cuda_graphs, max_batch),
               "--wait-inversion", "--wait-until", str(sentinel), "--poll", str(poll_s)]
        pr = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1)
        procs.append(pr)
        threads.append(_stream(pr, f"worker {k}"))
    while any(pr.poll() is None for pr in trainer_procs + procs):
        if not sentinel.exists() and all(tr.poll() is not None for tr in trainer_procs):
            sentinel.touch()                     # every trainer has exited: the workers stop waiting
        if on_poll is not None:
            on_poll()
        time.sleep(poll_s)
    sentinel.touch()
    for th in threads:
        th.join(timeout=5)
    sentinel.unlink(missing_ok=True)
    if on_poll is not None:
        on_poll()
    failed = {a: [p.name for p in todo[a] if not attack_done(p, out, a)] for a, _ in ATTACKS}
    for p in recordings:
        if all(attack_done(p, out, a) for a, _ in ATTACKS):
            drop_aux(p, aux_cache)
    print("failed: " + " | ".join(f"{a} {failed[a] or 'none'}" for a, _ in ATTACKS), flush=True)
    return {"failed": failed, "ran": ran, "skipped": skipped, "device": dname,
            "workers": [[p.name for p in g] for g in groups], "trainers": [[p.name for p in s] for s in shares]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m attacks.pipeline", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--recordings-dir", help="attacks every L*_r*.pt in it")
    src.add_argument("--recordings", nargs="+", help="these recording files")
    p.add_argument("--out", required=True, help="attack output directory (eval.score_all --attacks)")
    p.add_argument("--aux-cache", required=True, help="aux-set cache shared by the two attacks")
    p.add_argument("--device", default="auto", choices=list(aux_gradients.DEVICES),
                   help="auto (default): cuda if available, else cpu")
    p.add_argument("--batched", action="store_true", help="TS-Inverse's batched path (attacks/ts_inverse_batch.py)")
    p.add_argument("--workers", type=int, default=0,
                   help="W > 0: W TS-Inverse worker processes (batched) + 1 trainer process; 0 (default): one "
                        "recording at a time")
    p.add_argument("--cuda-graphs", action="store_true", help="batched TS-Inverse steps replayed as CUDA graphs")
    p.add_argument("--max-batch", type=int, default=0, help="at most this many inversions per batch (0: no limit)")
    p.add_argument("--trainers", type=int, default=1, help="with --workers: K trainer processes (default 1)")
    p.add_argument("--timing-dir", default=None, help="the trainer's per-recording timing JSONs go here")
    p.add_argument("--shard", type=int, default=0, help="this shard's recordings only (shard_recordings)")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--prep-worker", action="store_true", help=argparse.SUPPRESS)   # the trainer of --workers
    a = p.parse_args(argv)
    if a.prep_worker:
        return 1 if prep_worker(a.recordings, a.out, a.aux_cache, a.device, timing_dir=a.timing_dir) else 0
    recs = sorted(Path(a.recordings_dir).glob("L*_r*.pt")) if a.recordings_dir else [Path(r) for r in a.recordings]
    mine = shard_recordings(recs, a.shard, a.num_shards)
    aux = shard_aux_cache(a.aux_cache, a.shard, a.num_shards)
    print(f"{len(recs)} recordings, shard {a.shard} of {a.num_shards}: {len(mine)}", flush=True)
    if a.workers > 0:
        res = attack_parallel(mine, a.out, aux, a.device, a.workers, a.cuda_graphs, a.max_batch,
                              trainers=a.trainers, timing_dir=a.timing_dir)
    else:
        res = attack_all(mine, a.out, aux, device=a.device, batched=a.batched, cuda_graphs=a.cuda_graphs,
                         max_batch=a.max_batch)
    return 1 if any(res["failed"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())
