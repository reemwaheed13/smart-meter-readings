"""The full grid: 54 training runs, 162 recordings, both attacks on every recording (324 outputs), scoring, figures,
tables and the Tier A extras. Driven by two notebooks, one step per cell: notebooks/grid_train.ipynb (CPU runtime:
prepare, train) and notebooks/grid_attack.ipynb (GPU runtime: prepare, plan, attack, status, duplicates, score,
figures, tables, extras).

    python -m eval.grid prepare    --root ROOT     create every shared Drive folder (ONCE, on account 1, before any shard)
    python -m eval.grid train      --root ROOT --shard i --num-shards N     run j of the 54 goes to shard j mod N
    python -m eval.grid plan       --root ROOT --num-shards N               the attack shards and their estimated cost
    python -m eval.grid attack     --root ROOT --shard i --num-shards N [--workers W] [--trainers K] [--cuda-graphs]
    python -m eval.grid status     --root ROOT     x of 324 outputs present (exit 3 if not all; 4 on duplicates)
    python -m eval.grid duplicates --root ROOT     same-name copies under ROOT (exit 4 if any)
    python -m eval.grid score      --root ROOT     eval.score_all --blind same_date over all 324 -> ROOT/grid/results
    python -m eval.grid figures    --root ROOT     Figure 1 (eval.figures, per round position), Figure 2 (eval.exposure)
    python -m eval.grid tables     --root ROOT     forecast (MAE, RMSE), privacy totals, running cost; CSV, MD and LaTeX
    python -m eval.grid extras     --root ROOT     Tier A extras (eval/grid_extra.py) -> ROOT/grid/results_extra

Every step skips work already on Drive. The attack settings are not touched here: the attacks are attacks.pipeline's
(TS-Inverse batched, the learned inverter, one aux set per recording), with their fingerprints, so the gate's 54
level-1 outputs in ROOT/attacks/attack_outputs are skipped by name.

Drive safety (drive_io; README, "Full grid"): each step's working files live under a local scratch folder
(--scratch, /content/scratch in Colab): training runs, recording copies, TS-Inverse's _work parts and inversion
models, aux sets, the daily-means cache, the trainer/worker sentinel and the timing records. Only the parent process
touches Drive: it reads the recordings and finished outputs, and copies each finished output to its final name there
(drive_io.Publisher: written straight to the final name, verified by waiting up to 5 minutes). The shared folders are
created only by `prepare`; no other step creates any folder on Drive, and one that finds a shared folder missing
stops. status and score refuse while same-name copies exist under ROOT (ROOT/_duplicates/ is skipped: it holds copies
by design). The gate's leftovers (moved to ROOT/_duplicates/gate_leftovers/) and their old places
(attacks/attack_outputs/_work/, attacks/aux_cache/) are never read or recreated.

Layout under ROOT (MyDrive/smart-meter-fl in Colab):
    ROOT/grid/recordings/          162 recordings (train.run, via local scratch)       [gate: the 27 level-1 ones]
    ROOT/grid/logs/                54 runs' CSV logs, test JSONs (and level-1 norms)
    ROOT/attacks/attack_outputs/   <recording>__{tsinverse,inverter}.{pt,json}        [gate: the 54 level-1 outputs]
    ROOT/grid/attack_timing/       per attack session: per-recording timing CSV and the utilisation summary
    ROOT/grid/results/             scores (summary.md, summary.csv, per_house.csv, per_day.csv, per_window.csv),
                                   figures, tables (.csv, .md, .tex)
    ROOT/grid/results_extra/       Tier A extras only (labelled "extra"; never changes the core results)
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as _dt
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import common
import drive_io
from eval import gate_level1 as G

ATTACK_NAMES = G.ATTACK_NAMES                    # ("tsinverse", "inverter")
DEFAULT_SCRATCH = "/content/scratch"


# --------------------------------------------------------------------------- layout

def layout(root: str | Path) -> dict:
    root = Path(root)
    grid, attacks = root / "grid", root / "attacks"
    return {"root": root, "grid": grid, "recordings": grid / "recordings", "logs": grid / "logs",
            "attacks": attacks, "attack_outputs": attacks / "attack_outputs", "timing": grid / "attack_timing",
            "results": grid / "results", "extra": grid / "results_extra"}


TRAIN_DIRS = ("grid", "recordings", "logs")
ATTACK_DIRS = ("grid", "recordings", "attacks", "attack_outputs", "timing", "results", "extra")
SHARED_DIRS = ("grid", "recordings", "logs", "attacks", "attack_outputs", "timing", "results", "extra")


def shared_dirs(root: str | Path, keys=SHARED_DIRS) -> list[Path]:
    L = layout(root)
    return [L[k] for k in keys]


def prepare(root: str | Path, timeout_s: float = drive_io.VERIFY_TIMEOUT_S,
            poll_s: float = drive_io.VERIFY_POLL_S) -> list[Path]:
    """Create every shared folder of the grid (once, on account 1). Idempotent; waits until they are visible."""
    made = drive_io.prepare_dirs(root, shared_dirs(root), timeout_s, poll_s)
    for d in shared_dirs(root):
        print(f"  {'created' if d in made else 'exists '}  {d}", flush=True)
    for d in drive_io.ignored_dirs(root):
        if d.exists():
            print(f"  ignored  {d} (same-name copies / gate leftovers: never read or scanned)", flush=True)
    return made


# --------------------------------------------------------------------------- the 54 runs and 162 recordings

def grid_runs(cfg: dict) -> list[tuple]:
    """(level, eps, n, k) of the 54 runs in run order: level 1 (9), level 2 at each eps (18), level 3 at each eps (27);
    within a level: eps, then n, then k."""
    exp = cfg["experiment"]
    ns, ks = [int(n) for n in exp["n"]], [int(k) for k in exp["neighbourhoods_k"]]
    runs = [(1, None, n, k) for n in ns for k in ks]
    runs += [(2, e, n, k) for e in exp["eps"]["level2"] for n in ns for k in ks]
    runs += [(3, e, n, k) for e in exp["eps"]["level3"] for n in ns for k in ks]
    return runs


def grid_settings(root: str | Path, config_path: str | Path = "config.yaml") -> list:
    """train.settings.RunSettings of the 54 runs, writing to ROOT/grid (frozen calibration from config.yaml)."""
    from train.settings import resolve
    cfg = common.load_config(config_path)
    G.frozen_calibration(cfg)
    out = layout(root)["grid"]
    return [resolve(level, "none" if eps is None else eps, n, k, out_dir=out, config_path=config_path)
            for level, eps, n, k in grid_runs(cfg)]


def grid_recordings(root: str | Path, config_path: str | Path = "config.yaml") -> list[Path]:
    """The 162 recording paths on Drive, exactly as train.run writes them (rounds 1, (T+1)//2, T of each run)."""
    from train.recorder import recording_path, rounds_to_record
    return [recording_path(s, r) for s in grid_settings(root, config_path) for r in rounds_to_record(s.T)]


# --------------------------------------------------------------------------- training (CPU runtime)

def train_shard(root: str | Path, scratch: str | Path, shard: int = 0, num_shards: int = 1,
                config_path: str | Path = "config.yaml", run=None,
                timeout_s: float = drive_io.VERIFY_TIMEOUT_S, poll_s: float = drive_io.VERIFY_POLL_S) -> dict:
    """This shard's runs (run j of grid_runs goes to shard j mod N). A run whose recordings and logs are complete on
    Drive (train.run.is_complete) is skipped. Any other run is trained into local scratch (train.run.run_resumable,
    unchanged), then its files are copied to ROOT/grid/{recordings,logs} under their final names (replacing a partial
    file of that name) and verified there. Returns {"trained": [...], "skipped": [...]}."""
    from train.run import is_complete, run_files, run_resumable
    if not 0 <= shard < num_shards:
        raise ValueError(f"need 0 <= shard < num_shards, got {shard}, {num_shards}")
    L = layout(root)
    drive_io.require_dirs(shared_dirs(root, TRAIN_DIRS))
    run = run or run_resumable
    settings = grid_settings(root, config_path)
    mine = [s for j, s in enumerate(settings) if j % num_shards == shard]
    print(f"shard {shard} of {num_shards}: {len(mine)} of the {len(settings)} runs: "
          + ", ".join(s.run_name for s in mine), flush=True)
    base = Path(scratch) / f"grid_train_shard{shard}of{num_shards}"
    pub = drive_io.Publisher(base / "published.json", timeout_s, poll_s)
    trained, skipped = [], []
    for s in mine:
        if is_complete(s):
            print(f"[{s.run_name}] complete on Drive, skipping", flush=True)
            skipped.append(s.run_name)
            continue
        loc = dataclasses.replace(s, recordings_dir=base / s.run_name / "recordings", logs_dir=base / s.run_name / "logs")
        run(loc)
        if not is_complete(loc):
            raise RuntimeError(f"[{s.run_name}] the run's local files are incomplete in {base / s.run_name}")
        for f in run_files(loc):
            dst = (s.recordings_dir if f.parent == loc.recordings_dir else s.logs_dir) / f.name
            pub.publish(f, dst)
        pub.poll()
        print(f"[{s.run_name}] copied to Drive ({len(run_files(loc))} files)", flush=True)
        trained.append(s)
    pub.wait_all()
    for s in trained:
        if not drive_io.wait_until(lambda: is_complete(s), timeout_s, poll_s):
            raise drive_io.NotVisible(f"[{s.run_name}] not complete on Drive {timeout_s:g}s after the copy")
    print(f"shard {shard}: {len(skipped)} runs already complete, {len(trained)} trained", flush=True)
    return {"trained": [s.run_name for s in trained], "skipped": skipped}


# --------------------------------------------------------------------------- shard plan and cost estimate

# Cost model, in seconds on the gate's runtime (T4, 2 CPU cores). Measured in the gate (level 1): aux set + inversion
# model 179-192 s per recording, learned inverter 107-115 s, TS-Inverse 12-36 s per recording (n = 5 ... 20). The gate
# did not time the aux set apart from the inversion model: AUX_S is an assumed share. A level-3 aux sample holds n
# attacker houses (n gradients instead of 1), so its aux set is taken as n times the level-1 one. TS-Inverse: ms per
# batched step = STEP_MS[0] + STEP_MS[1] * (fake houses in the batch), fitted to 12 s (n = 5) and 36 s (n = 20) for
# 20,001 steps; a level-3 batch of B recordings has B*n fake houses and 20,000*n steps. Estimates only.
AUX_S, INVERSION_S, INVERTER_S = 20.0, 165.0, 111.0
STEP_MS = (0.2, 0.08)


def parse_name(name: str) -> tuple[int, int]:
    from attacks import pipeline
    return pipeline.level_and_n(name)


def trainer_cost(name: str) -> dict:
    level, n = parse_name(name)
    aux = AUX_S * (n if level == 3 else 1)
    return {"aux": aux, "inversion_model": INVERSION_S, "inverter": INVERTER_S,
            "total": aux + INVERSION_S + INVERTER_S}


def ts_cost(names: list) -> float:
    """Estimated TS-Inverse seconds of one worker unit (a level-1/2 recording, or a level-3 batch of one n)."""
    names = [Path(x).name for x in names]
    level, n = parse_name(names[0])
    if level == 3:
        steps, houses = 20000 * n + 1, len(names) * n
    else:
        steps, houses = 20001, n
    return steps * (STEP_MS[0] + STEP_MS[1] * houses) / 1000.0


def shard_plan(names: list[str], num_shards: int) -> list[list[str]]:
    """Which recordings each attack shard does; depends only on the names and num_shards (the same on every account).
    Level-3 recordings: dealt out in turn per n (sorted by name), so every shard gets the same share of the expensive
    n = 20 ones (and of n = 10, n = 5). Level-2 recordings: largest estimated trainer cost first, each to the shard with
    the least estimated cost so far (ties: the lowest shard). Level-1 recordings: attacked in the gate (their outputs
    are skipped by name), dealt out in turn at no cost. Every recording goes to exactly one shard."""
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    names = sorted(Path(x).name for x in names)
    if len(set(names)) != len(names):
        raise ValueError("two recordings have the same name")
    plan = [[] for _ in range(num_shards)]
    load = [0.0] * num_shards
    by = {}
    for x in names:
        by.setdefault(parse_name(x), []).append(x)
    for (level, n), xs in sorted(by.items()):
        if level == 1:
            for j, x in enumerate(xs):
                plan[j % num_shards].append(x)
        elif level == 3:
            for j, x in enumerate(xs):
                plan[j % num_shards].append(x)
                load[j % num_shards] += trainer_cost(x)["total"]
    level2 = [x for (level, _), xs in sorted(by.items()) if level == 2 for x in xs]
    for x in sorted(level2, key=lambda x: (-trainer_cost(x)["total"], x)):
        k = min(range(num_shards), key=lambda i: (load[i], i))
        plan[k].append(x)
        load[k] += trainer_cost(x)["total"]
    return [sorted(p) for p in plan]


def shard_estimate(names: list[str], workers: int = 2, trainers: int = 1) -> dict:
    """Estimated seconds for these (not yet attacked) recordings: the trainer's parts, each TS-Inverse worker's load
    (pipeline.assign_workers with ts_cost) and the wall time ~ max(trainer total / trainers, busiest worker)."""
    from attacks import pipeline
    parts = {"aux": 0.0, "inversion_model": 0.0, "inverter": 0.0}
    for x in names:
        c = trainer_cost(x)
        for k in parts:
            parts[k] += c[k]
    trainer = sum(parts.values())
    groups = pipeline.assign_workers([Path(x) for x in names], max(1, workers), 0, ts_cost) if names else []
    loads = []
    for g in groups:
        l3 = {}
        tot = 0.0
        for p in g:
            level, n = parse_name(p.name)
            if level == 3:
                l3.setdefault(n, []).append(p)
            else:
                tot += ts_cost([p])
        tot += sum(ts_cost(ps) for ps in l3.values())
        loads.append(tot)
    return {"recordings": len(names), "trainer_s": trainer, **{f"{k}_s": v for k, v in parts.items()},
            "workers_s": loads, "wall_s": max([trainer / max(1, trainers)] + loads)}


def _h(s: float) -> str:
    return f"{s / 3600:.1f} h"


def print_plan(plan: list[list[str]], done: set, workers: int = 2, trainers: int = 1, only: int | None = None) -> None:
    """Every shard's recording list and the estimated cost of what is left in it (done: names whose two outputs are
    on Drive, by name)."""
    total = sum(len(p) for p in plan)
    for i, names in enumerate(plan):
        if only is not None and i != only:
            continue
        left = [x for x in names if x not in done]
        counts = {}
        for x in names:
            level, n = parse_name(x)
            counts[(level, n)] = counts.get((level, n), 0) + 1
        est = shard_estimate(left, workers, trainers)
        mix = ", ".join(f"L{lv} n={n}: {c}" for (lv, n), c in sorted(counts.items()))
        print(f"shard {i} of {len(plan)}: {len(names)} of {total} recordings ({mix}); {len(names) - len(left)} already "
              f"attacked, {len(left)} to do", flush=True)
        print(f"  estimated: trainer {_h(est['trainer_s'])} (aux sets {_h(est['aux_s'])}, inversion models "
              f"{_h(est['inversion_model_s'])}, learned inverter {_h(est['inverter_s'])}) with {trainers} trainer(s); "
              f"TS-Inverse workers " + " / ".join(_h(s) for s in est["workers_s"]) + f"; wall about "
              f"{_h(est['wall_s'])}", flush=True)
        for j in range(0, len(names), 6):
            print("    " + "  ".join(("*" if x in done else " ") + x for x in names[j:j + 6]), flush=True)
    print("  (* = both outputs already on Drive; estimates from the gate's T4 timings, see eval.grid's cost model)",
          flush=True)


def outputs_by_name(attack_outputs: str | Path) -> set:
    """Recording names (.pt) whose two outputs (.pt and .json of both attacks) exist in attack_outputs, by name."""
    d = Path(attack_outputs)
    have = set(os.listdir(d)) if d.is_dir() else set()
    stems = {f.split("__")[0] for f in have if "__" in f}
    return {f"{s}.pt" for s in stems if all(f"{s}__{a}.{e}" in have for a in ATTACK_NAMES for e in ("pt", "json"))}


# --------------------------------------------------------------------------- utilisation (attack sessions)

def _cpu_times():
    try:
        with open("/proc/stat") as f:
            v = [float(x) for x in f.readline().split()[1:]]
        return sum(v), v[3] + (v[4] if len(v) > 4 else 0.0)           # total, idle + iowait
    except (OSError, ValueError, IndexError):
        return None


def _gpu_sample():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        util, mem = r.stdout.strip().splitlines()[0].split(",")
        return float(util), float(mem)
    except Exception:
        return None


class Utilisation:
    """Samples whole-machine CPU busy % (/proc/stat, all cores) and GPU utilisation % and memory (nvidia-smi) every
    every_s seconds in a thread; summary() gives means and maxima. Measured, not estimated."""

    def __init__(self, every_s: float = 30.0, report_every_s: float = 600.0):
        self.every_s, self.report_every_s = every_s, report_every_s
        self.cpu, self.gpu, self.mem = [], [], []
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        prev, last_report = _cpu_times(), time.monotonic()
        while not self._stop.wait(self.every_s):
            now = _cpu_times()
            if prev and now and now[0] > prev[0]:
                self.cpu.append(100.0 * (1 - (now[1] - prev[1]) / (now[0] - prev[0])))
            prev = now
            g = _gpu_sample()
            if g:
                self.gpu.append(g[0])
                self.mem.append(g[1])
            if time.monotonic() - last_report >= self.report_every_s:
                last_report = time.monotonic()
                print("  [utilisation] " + self.line(), flush=True)

    def start(self):
        self._th.start()
        return self

    def stop(self):
        self._stop.set()
        self._th.join(timeout=5)
        return self.summary()

    def summary(self) -> dict:
        m = lambda xs: statistics.fmean(xs) if xs else None   # noqa: E731
        return {"cpu_cores": os.cpu_count(), "samples": len(self.cpu), "every_s": self.every_s,
                "cpu_busy_mean_pct": m(self.cpu), "cpu_busy_median_pct": statistics.median(self.cpu) if self.cpu else None,
                "gpu_util_mean_pct": m(self.gpu), "gpu_util_median_pct": statistics.median(self.gpu) if self.gpu else None,
                "gpu_mem_max_mib": max(self.mem) if self.mem else None}

    def line(self) -> str:
        s = self.summary()
        f = lambda x: "n/a" if x is None else f"{x:.0f}%"   # noqa: E731
        return (f"CPU busy {f(s['cpu_busy_mean_pct'])} of {s['cpu_cores']} cores (mean), GPU "
                f"{f(s['gpu_util_mean_pct'])} (mean), {s['samples']} samples every {s['every_s']:g}s")


# --------------------------------------------------------------------------- attacks (GPU runtime)

def scratch_layout(scratch: str | Path, shard: int, num_shards: int) -> dict:
    base = Path(scratch) / f"grid_attack_shard{shard}of{num_shards}"
    return {"base": base, "recordings": base / "recordings", "out": base / "attack_outputs",
            "aux": base / "aux_cache", "timing": base / "timing", "registry": base / "published.json"}


def ts_seconds(diag: dict) -> float:
    """TS-Inverse wall seconds of one recording from its diagnostics: each inversion's share of its batch."""
    return sum(float(i.get("wall_s") or 0.0) / max(1, int(i.get("batch") or 1)) for i in diag.get("inversions", []))


def attack_shard(root: str | Path, scratch: str | Path, shard: int = 0, num_shards: int = 1, workers: int = 2,
                 trainers: int = 1, cuda_graphs: bool = False, device: str = "auto",
                 config_path: str | Path = "config.yaml", poll_s: float = 5.0,
                 timeout_s: float = drive_io.VERIFY_TIMEOUT_S, verify_poll_s: float = drive_io.VERIFY_POLL_S,
                 monitor_s: float = 30.0) -> dict:
    """Both attacks on this shard's recordings (shard_plan). Finished outputs on Drive are skipped (by name and settings
    fingerprint, attacks.pipeline.attack_done). The rest run through attacks.pipeline.attack_parallel on local copies
    in scratch; each finished output is copied to ROOT/attacks/attack_outputs as soon as it is done (.pt first, the
    .json last) and verified. Logs, per recording, aux / inversion-model / learned-inverter / TS-Inverse seconds and a
    shard total, plus the measured CPU and GPU utilisation; both are also copied to ROOT/grid/attack_timing."""
    from attacks import pipeline
    from attacks.recording import load_recording
    if workers < 1 or trainers < 1:
        raise ValueError("the grid runs the parallel layout: workers >= 1 and trainers >= 1")
    L, S = layout(root), scratch_layout(scratch, shard, num_shards)
    drive_io.require_dirs(shared_dirs(root, ATTACK_DIRS))
    recs = grid_recordings(root, config_path)
    missing = [p.name for p in recs if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of the {len(recs)} recordings are not on Drive (run "
                                f"grid_train.ipynb first): {missing[:10]}")
    plan = shard_plan([p.name for p in recs], num_shards)
    print_plan(plan, outputs_by_name(L["attack_outputs"]), workers, trainers, only=shard)
    mine = [L["recordings"] / x for x in plan[shard]]

    # Finished on Drive (name + the current settings' fingerprint)? An output whose .json exists with OTHER settings
    # is never overwritten: that would mean the attack settings changed.
    done, stale = {}, []
    for p in mine:
        for a in ATTACK_NAMES:
            done[(p.name, a)] = pipeline.attack_done(p, L["attack_outputs"], a)
            js = pipeline.output_path(p, L["attack_outputs"], a).with_suffix(".json")
            if not done[(p.name, a)] and js.exists():
                stale.append(js.name)
    if stale:
        raise RuntimeError(f"{len(stale)} outputs on Drive were made with other attack settings: {stale[:10]}. Not "
                           "overwriting them; the attack settings must not change (config.yaml attacks).")
    todo = [p for p in mine if not all(done[(p.name, a)] for a in ATTACK_NAMES)]
    print(f"shard {shard}: {len(mine) - len(todo)} recordings finished on Drive, {len(todo)} to attack", flush=True)

    for d in (S["recordings"], S["out"], S["aux"], S["timing"]):
        d.mkdir(parents=True, exist_ok=True)
    local = []
    for p in todo:                                       # local copies: the subprocesses never touch Drive
        q = S["recordings"] / p.name
        if not (q.exists() and q.stat().st_size == p.stat().st_size):
            shutil.copyfile(p, q)
        load_recording(q)
        local.append(q)
        for a in ATTACK_NAMES:                           # one attack already on Drive: not redone locally
            if done[(p.name, a)] and not pipeline.attack_done(q, S["out"], a):
                pt = pipeline.output_path(p, L["attack_outputs"], a)
                shutil.copyfile(pt, S["out"] / pt.name)
                shutil.copyfile(pt.with_suffix(".json"), S["out"] / pt.with_suffix(".json").name)

    pub = drive_io.Publisher(S["registry"], timeout_s, verify_poll_s)
    published = {k for k, v in done.items() if v}
    finished = []                                         # recordings whose two outputs this session put on Drive

    def publish_ready():
        for q in local:
            for a in ATTACK_NAMES:
                if (q.name, a) in published or not pipeline.attack_done(q, S["out"], a):
                    continue
                pt = pipeline.output_path(q, S["out"], a)
                pub.publish(pt, L["attack_outputs"] / pt.name)                     # the .pt first,
                pub.publish(pt.with_suffix(".json"), L["attack_outputs"] / pt.with_suffix(".json").name)  # .json last
                published.add((q.name, a))
                if all((q.name, b) in published for b in ATTACK_NAMES):
                    finished.append(q)
                    print(f"  [done] {q.name}: both outputs copied to Drive", flush=True)
        pub.poll()

    publish_ready()                                       # finished locally by an earlier run of this cell
    monitor = Utilisation(monitor_s).start()
    t0 = time.time()
    left = [q for q in local if not all((q.name, a) in published for a in ATTACK_NAMES)]
    res = {"failed": {a: [] for a in ATTACK_NAMES}}
    if left:
        res = pipeline.attack_parallel(left, S["out"], S["aux"], device, workers, cuda_graphs, 0, poll_s=poll_s,
                                       trainers=trainers, on_poll=publish_ready, timing_dir=S["timing"],
                                       worker_cost=ts_cost)
    publish_ready()
    util = monitor.stop()
    pub.wait_all()
    wall = time.time() - t0
    # Timing rows once every process has exited (the trainer writes a recording's timing after its outputs exist).
    timings = {q.name: _timing_row(q, S) for q in finished}
    for t in timings.values():
        print("  " + _timing_line(t), flush=True)
    _report(shard, num_shards, timings, util, wall, workers, trainers, L, S, pub)
    not_published = [f"{q.name}:{a}" for q in local for a in ATTACK_NAMES if (q.name, a) not in published]
    return {"failed": res["failed"], "not_published": not_published, "timings": timings, "utilisation": util,
            "wall_s": wall}


def _timing_row(q: Path, S: dict) -> dict:
    from attacks import pipeline
    t = {"recording": q.name}
    tj = S["timing"] / f"{q.stem}.json"
    if tj.exists():
        rec = json.loads(tj.read_text())
        t.update({k: rec.get(k) for k in ("aux_s", "aux_from_cache", "inversion_model_s", "inverter_s", "device")})
    dj = pipeline.output_path(q, S["out"], "tsinverse").with_suffix(".json")
    d = json.loads(dj.read_text()) if dj.exists() else {}
    t["tsinverse_s"] = ts_seconds(d) if d else None
    t["tsinverse_batch"] = max((int(i.get("batch") or 1) for i in d.get("inversions", [])), default=1)
    return t


def _timing_line(t: dict) -> str:
    f = lambda x: "   -  " if x is None else f"{x:6.0f}s"   # noqa: E731
    return (f"{t['recording']:28s} aux {f(t.get('aux_s'))}  inversion model {f(t.get('inversion_model_s'))}  "
            f"inverter {f(t.get('inverter_s'))}  TS-Inverse {f(t.get('tsinverse_s'))}"
            + (f" (share of a batch of {t['tsinverse_batch']})" if t.get("tsinverse_batch", 1) > 1 else ""))


TIMING_COLUMNS = ["recording", "aux_s", "aux_from_cache", "inversion_model_s", "inverter_s", "tsinverse_s",
                  "tsinverse_batch", "device"]


def _report(shard, num_shards, timings, util, wall, workers, trainers, L, S, pub) -> None:
    tot = {k: sum(float(t.get(k) or 0.0) for t in timings.values())
           for k in ("aux_s", "inversion_model_s", "inverter_s", "tsinverse_s")}
    print(f"\nshard {shard} of {num_shards}, this session: {len(timings)} recordings attacked in {_h(wall)} wall "
          f"({workers} TS-Inverse workers, {trainers} trainer(s))", flush=True)
    print(f"  totals: aux sets {_h(tot['aux_s'])}, inversion models {_h(tot['inversion_model_s'])}, learned inverter "
          f"{_h(tot['inverter_s'])} (trainer {_h(tot['aux_s'] + tot['inversion_model_s'] + tot['inverter_s'])}); "
          f"TS-Inverse {_h(tot['tsinverse_s'])}", flush=True)
    print("  measured utilisation: " + ", ".join(f"{k} {v:.1f}" if isinstance(v, float) else f"{k} {v}"
                                                 for k, v in util.items()), flush=True)
    if not timings:
        return
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"shard{shard}of{num_shards}_{stamp}"           # a new name per session: never replaces anything
    csv_path = S["base"] / f"{name}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TIMING_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for t in timings.values():
            w.writerow(t)
    util_path = S["base"] / f"{name}_utilisation.json"
    util_path.write_text(json.dumps({**util, "wall_s": wall, "workers": workers, "trainers": trainers,
                                     "totals_s": tot, "recordings": len(timings)}, indent=1))
    pub.publish(csv_path, L["timing"] / csv_path.name)
    pub.publish(util_path, L["timing"] / util_path.name)
    pub.wait_all()


# --------------------------------------------------------------------------- status, duplicates, scoring

def status(root: str | Path, config_path: str | Path = "config.yaml") -> tuple[int, int, list[str]]:
    """(present, total, missing): the 324 outputs with the current settings on Drive. Refuses (DuplicatesFound)
    while same-name copies exist under ROOT."""
    from attacks import pipeline
    drive_io.refuse_duplicates(root)
    L = layout(root)
    recs = grid_recordings(root, config_path)
    missing = [f"{p.stem}__{a}" for p in recs for a in ATTACK_NAMES
               if not (p.exists() and pipeline.attack_done(p, L["attack_outputs"], a))]
    total = 2 * len(recs)
    return total - len(missing), total, missing


def results_scratch(scratch: str | Path) -> Path:
    return Path(scratch) / "grid_results"


def publish_dir(src: Path, dst: Path, pub: drive_io.Publisher, names: list[str] | None = None) -> list[Path]:
    """Copy the files of a local folder (or only `names`) to a shared Drive folder under the same names."""
    files = [src / n for n in names] if names is not None else sorted(f for f in src.iterdir() if f.is_file())
    for f in files:
        pub.publish(f, dst / f.name)
    return files


def score(root: str | Path, scratch: str | Path, config_path: str | Path = "config.yaml",
          timeout_s: float = drive_io.VERIFY_TIMEOUT_S, poll_s: float = drive_io.VERIFY_POLL_S) -> bool:
    """eval.score_all --blind same_date over all 324 outputs into local scratch, then copied to ROOT/grid/results
    (summary.md, summary.csv, per_house.csv, per_day.csv, per_window.csv). Skipped if per_window.csv on Drive already
    covers every output and is newer than all of them. Refuses while duplicates exist or an output is missing."""
    from eval import score_all
    drive_io.refuse_duplicates(root)
    L = layout(root)
    drive_io.require_dirs(shared_dirs(root, ("grid", "recordings", "attack_outputs", "results")))
    recs = grid_recordings(root, config_path)
    outs = G.attack_outputs(recs, L["attack_outputs"])
    miss = [p.name for p in outs if not p.exists()]
    if miss:
        raise FileNotFoundError(f"{len(miss)} of the {len(outs)} attack outputs are missing (status): {miss[:10]}")
    if G.scores_complete(L["results"], recs, L["attack_outputs"]):
        print(f"scores in {L['results']} are complete, skipping", flush=True)
        return False
    out = results_scratch(scratch) / "core"
    if out.exists():
        shutil.rmtree(out)
    score_all.main(["--recordings", str(L["recordings"]), "--attacks", str(L["attack_outputs"]), "--out", str(out),
                    "--blind", "same_date", "--drive-root", str(L["root"]), "--only", *[p.stem for p in recs]])
    pub = drive_io.Publisher(results_scratch(scratch) / "published.json", timeout_s, poll_s)
    publish_dir(out, L["results"], pub)
    pub.wait_all()
    return True


def fetch_results(root: str | Path, scratch: str | Path, names=("summary.csv", "per_house.csv")) -> Path:
    """Local copies of the scored results (read from ROOT/grid/results)."""
    L = layout(root)
    d = results_scratch(scratch) / "input"
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        src = L["results"] / n
        if not src.exists():
            raise FileNotFoundError(f"{src} is missing: run the score step first")
        shutil.copyfile(src, d / n)
    return d


# --------------------------------------------------------------------------- figures

def figures(root: str | Path, scratch: str | Path, config_path: str | Path = "config.yaml",
            timeout_s: float = drive_io.VERIFY_TIMEOUT_S, poll_s: float = drive_io.VERIFY_POLL_S) -> list[Path]:
    """Figure 1 (eval.figures: one per attacked round position: 1, (T+1)//2, T) and Figure 2 (eval.exposure: level-3
    per-house exposure, with exposure.csv), made locally and copied to ROOT/grid/results."""
    import pandas as pd
    from eval import exposure
    from eval import figures as F
    L = layout(root)
    drive_io.require_dirs([L["results"]])
    src = fetch_results(root, scratch)
    out = results_scratch(scratch) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    summary, per_house = pd.read_csv(src / "summary.csv"), pd.read_csv(src / "per_house.csv", dtype={"house": str})
    T = G.frozen_calibration(common.load_config(config_path))["T"]
    names = [Path(p).name for p in F.plot_positions(summary, str(out), T)]
    g3, table = exposure.analyse(per_house)
    if g3.empty:
        raise RuntimeError("no level-3 rows in per_house.csv: Figure 2 needs the level-3 scores")
    table.to_csv(out / "exposure.csv", index=False)
    exposure.plot(g3, str(out / "fig_exposure.png"))
    names += ["exposure.csv", "fig_exposure.png"]
    pub = drive_io.Publisher(results_scratch(scratch) / "published.json", timeout_s, poll_s)
    files = publish_dir(out, L["results"], pub, names)
    pub.wait_all()
    for f in files:
        print(f"wrote {L['results'] / f.name}", flush=True)
    return files


# --------------------------------------------------------------------------- tables

def latex_tabular(header: list[str], rows: list[list[str]], align: str | None = None) -> str:
    """A booktabs tabular. Cells are written as given (escape them with tex())."""
    align = align or "l" * len(header)
    out = [f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    out += [" & ".join(r) + " \\\\" for r in rows]
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def tex(x) -> str:
    s = str(x)
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#")):
        s = s.replace(a, b)
    return s


def _pm(m, se, fmt=".3g") -> str:
    if m is None or (isinstance(m, float) and math.isnan(m)):
        return "n/a"
    return f"{m:{fmt}}" + ("" if se is None or (isinstance(se, float) and math.isnan(se)) else f" ± {se:{fmt}}")


def _pm_tex(m, se, fmt=".3g") -> str:
    return _pm(m, se, fmt).replace("±", "$\\pm$")


def eps_label(eps) -> str:
    return "none" if eps is None or eps == 0 else f"{float(eps):g}"


def running_cost_rows(root: str | Path, config_path: str | Path = "config.yaml") -> list[dict]:
    """One row per run: median round_time_s over rounds 2..T and mean bytes per house per round
    (train.costs.running_cost), with the run's CPU model and cores from its test JSON."""
    from train.costs import running_cost
    rows = []
    for s in grid_settings(root, config_path):
        c = running_cost(s.logs_dir / f"{s.run_name}.csv")
        env = json.loads((s.logs_dir / f"{s.run_name}_test.json").read_text()).get("env", {})
        rows.append({"run": s.run_name, "level": s.level, "eps": eps_label(s.eps), "n": s.n, "k": s.k, "T": s.T,
                     "median_round_time_s": c["median_round_time_s"], "bytes_per_house": c["bytes_per_house"],
                     "cpu_model": env.get("cpu_model"), "cpu_cores": env.get("cpu_cores")})
    return rows


def running_cost_table(rows: list[dict]) -> list[dict]:
    """Per (level, n), pooling eps and k: mean and SE over runs of the per-run median round_time_s; mean bytes."""
    from eval.metrics import mean_se
    out = []
    for level in sorted({r["level"] for r in rows}):
        for n in sorted({r["n"] for r in rows if r["level"] == level}):
            g = [r for r in rows if r["level"] == level and r["n"] == n]
            t, t_se = mean_se([r["median_round_time_s"] for r in g])
            b, b_se = mean_se([r["bytes_per_house"] for r in g])
            out.append({"level": level, "n": n, "runs": len(g), "median_round_time_s": t, "median_round_time_se": t_se,
                        "bytes_per_house": b, "bytes_per_house_se": b_se})
    return out


def privacy_rows(config_path: str | Path = "config.yaml") -> list[dict]:
    """zCDP totals (train.accountant.total_eps) for every level-2/3 eps and n, over T[n] rounds."""
    from train import accountant
    cfg = common.load_config(config_path)
    cal = G.frozen_calibration(cfg)
    delta, sig = float(cfg["dp"]["delta"]), cfg["dp"].get("sigma") or {}
    rows = []
    for level, key in ((2, "level2"), (3, "level3")):
        for eps in cfg["experiment"]["eps"][key]:
            s = sig.get(eps) if eps is not None else 0.0
            sigma = float(s) if s is not None else common.sigma_for(eps, cal["C"], delta)
            for n, T in sorted(cal["T"].items()):
                rows.append({"level": level, "eps_per_round": eps_label(eps), "n": n, "T": T, "C": cal["C"],
                             "sigma": sigma, "eps_total": accountant.total_eps(cal["C"], sigma, T, delta)})
    return rows


def tables(root: str | Path, scratch: str | Path, config_path: str | Path = "config.yaml",
           timeout_s: float = drive_io.VERIFY_TIMEOUT_S, poll_s: float = drive_io.VERIFY_POLL_S) -> list[Path]:
    """The forecast table (eval.forecast_table: test MAE and RMSE, mean ± SE over k), the privacy totals
    (train.accountant) and the running cost (median round_time_s over rounds 2..T, bytes per house per round, per level
    and n, with the CPU model from the logs); CSV, Markdown and LaTeX, copied to ROOT/grid/results."""
    from eval import forecast_table
    from train import accountant
    L = layout(root)
    drive_io.require_dirs([L["logs"], L["results"]])
    out = results_scratch(scratch) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    names = []

    df = forecast_table.collect(str(L["logs"]))
    if df.empty:
        raise FileNotFoundError(f"no *_test.json in {L['logs']}")
    names += [Path(p).name for p in forecast_table.write(forecast_table.summarise(df), str(out))]

    accountant.main(["--out", str(out)])                          # privacy_table.csv, as the module writes it
    names.append("privacy_table.csv")
    prv = privacy_rows(config_path)
    with open(out / "privacy.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(prv[0]))
        w.writeheader()
        w.writerows(prv)
    fmt_e = lambda e: "∞" if math.isinf(e) else f"{e:.4g}"   # noqa: E731
    md = ["Privacy (zCDP accountant, train.accountant): total ε over T[n] rounds, δ = "
          f"{common.load_config(config_path)['dp']['delta']:g}, sensitivity C. The per-round ε is a label that sets σ.",
          "", "| Level | ε per round | Houses | T | σ | ε total |", "|---|---|---|---|---|---|"]
    md += [f"| {r['level']} | {r['eps_per_round']} | {r['n']} | {r['T']} | {r['sigma']:.4g} | {fmt_e(r['eps_total'])} |"
           for r in prv]
    (out / "privacy.md").write_text("\n".join(md) + "\n")
    (out / "privacy.tex").write_text(latex_tabular(
        ["Level", "$\\varepsilon$ per round", "Houses", "$T$", "$\\sigma$", "$\\varepsilon$ total"],
        [[str(r["level"]), r["eps_per_round"], str(r["n"]), str(r["T"]), f"{r['sigma']:.4g}",
          "$\\infty$" if math.isinf(r["eps_total"]) else f"{r['eps_total']:.4g}"] for r in prv], "rlrrrr"))
    names += ["privacy.csv", "privacy.md", "privacy.tex"]

    runs = running_cost_rows(root, config_path)
    with open(out / "running_cost_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0]))
        w.writeheader()
        w.writerows(runs)
    tab = running_cost_table(runs)
    with open(out / "running_cost.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tab[0]))
        w.writeheader()
        w.writerows(tab)
    cpus = sorted({f"{r['cpu_model']} ({r['cpu_cores']} cores)" for r in runs})
    cpu_note = "CPU: " + "; ".join(cpus) + (" (the runs did not all use the same CPU)" if len(cpus) > 1 else "")
    md = ["Running cost per round (training, CPU): median `round_time_s` over rounds 2..T of each run (round 1 is the "
          "warm-up), mean ± SE over the runs at that level and n (all eps and k); bytes sent per house per round.",
          "", cpu_note, "", "| Level | Houses | Runs | Time per round (s) | Bytes per house per round |", "|---|---|---|---|---|"]
    md += [f"| {r['level']} | {r['n']} | {r['runs']} | {_pm(r['median_round_time_s'], r['median_round_time_se'])} | "
           f"{_pm(r['bytes_per_house'], r['bytes_per_house_se'], '.4g')} |" for r in tab]
    (out / "running_cost.md").write_text("\n".join(md) + "\n")
    (out / "running_cost.tex").write_text(f"% {tex(cpu_note)}\n" + latex_tabular(
        ["Level", "Houses", "Runs", "Time per round (s)", "Bytes per house per round"],
        [[str(r["level"]), str(r["n"]), str(r["runs"]), _pm_tex(r["median_round_time_s"], r["median_round_time_se"]),
          _pm_tex(r["bytes_per_house"], r["bytes_per_house_se"], ".4g")] for r in tab], "rrrll"))
    names += ["running_cost_runs.csv", "running_cost.csv", "running_cost.md", "running_cost.tex"]

    pub = drive_io.Publisher(results_scratch(scratch) / "published.json", timeout_s, poll_s)
    files = publish_dir(out, L["results"], pub, names)
    pub.wait_all()
    print((out / "forecast.md").read_text())
    print((out / "privacy.md").read_text())
    print((out / "running_cost.md").read_text())
    return files


# --------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m eval.grid", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["prepare", "train", "plan", "attack", "status", "duplicates", "score", "figures",
                                    "tables", "extras"])
    p.add_argument("--root", required=True, help="MyDrive/smart-meter-fl in Colab (or its shortcut)")
    p.add_argument("--scratch", default=DEFAULT_SCRATCH, help="local working folder (default /content/scratch)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--workers", type=int, default=2, help="attack: TS-Inverse worker processes")
    p.add_argument("--trainers", type=int, default=1, help="attack: trainer processes (aux set, inversion model, "
                                                           "learned inverter)")
    p.add_argument("--cuda-graphs", action="store_true", help="attack: batched steps replayed as CUDA graphs")
    p.add_argument("--config", default="config.yaml", help=argparse.SUPPRESS)
    p.add_argument("--allow-fake", action="store_true", help=argparse.SUPPRESS)        # tests only
    a = p.parse_args(argv)
    try:
        cal = G.frozen_calibration(common.load_config(a.config))
    except G.NotFrozen as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if a.step in ("train", "plan", "attack", "status", "score", "extras"):
        import data
        if getattr(data, "FAKE", False) and not a.allow_fake:
            print("error: data.py is the FAKE stub; the grid needs the real London data", file=sys.stderr)
            return 2
    try:
        if a.step == "prepare":
            prepare(a.root)
        elif a.step == "train":
            print(f"calibration: lr = {cal['lr']:g}, C = {cal['C']:g}, T = {cal['T']}", flush=True)
            train_shard(a.root, a.scratch, a.shard, a.num_shards, a.config)
        elif a.step == "plan":
            names = [x.name for x in grid_recordings(a.root, a.config)]
            print_plan(shard_plan(names, a.num_shards), outputs_by_name(layout(a.root)["attack_outputs"]),
                       a.workers, a.trainers)
        elif a.step == "attack":
            res = attack_shard(a.root, a.scratch, a.shard, a.num_shards, a.workers, a.trainers, a.cuda_graphs,
                               config_path=a.config)
            if any(res["failed"].values()) or res["not_published"]:
                print(f"FAILED: {res['failed']}, not on Drive: {res['not_published'][:10]}", flush=True)
                return 1
        elif a.step == "status":
            have, total, missing = status(a.root, a.config)
            print(f"{have} of {total} attack outputs present" + ("" if not missing else
                  f"; missing ({len(missing)}): " + ", ".join(missing[:40]) + (" ..." if len(missing) > 40 else "")))
            return 0 if not missing else 3
        elif a.step == "duplicates":
            dups = drive_io.find_duplicates(a.root)
            for d in drive_io.ignored_dirs(a.root):
                if d.exists():
                    print(f"ignored (same-name copies / gate leftovers, never read or scanned): {d}")
            if dups:
                print(f"{len(dups)} same-name duplicate(s) under {a.root}:\n  " + "\n  ".join(dups))
                return 4
            print(f"no same-name duplicates under {a.root}")
        elif a.step == "score":
            score(a.root, a.scratch, a.config)
            print((layout(a.root)["results"] / "summary.md").read_text())
        elif a.step == "figures":
            figures(a.root, a.scratch, a.config)
        elif a.step == "tables":
            tables(a.root, a.scratch, a.config)
        elif a.step == "extras":
            from eval import grid_extra
            grid_extra.run(a.root, a.scratch, a.config)
    except drive_io.DuplicatesFound as e:
        print(f"error: {e}", file=sys.stderr)
        return 4
    except drive_io.SharedFolderMissing as e:
        print(f"error: {e}", file=sys.stderr)
        return 5
    return 0


if __name__ == "__main__":
    sys.exit(main())
