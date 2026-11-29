"""TS-Inverse's batched path (attacks/ts_inverse_batch.py) is the same attack as the sequential one
(ts_inverse.invert / attack_recording), plus sharding, the parallel pipeline and score_all's completeness check.
Fake data only. The cuda tests run only where a GPU exists (Colab GPU runtime).

Tolerances (measured values in the README, "Attack speed"):
  * float64, 50 steps, every level: loss, total, both raw gradients and both windows agree at every step to
    TOL64 = 1e-10 of their scale (measured <= 1e-15), with no sign flip. In float64, rounding (~1e-16) never
    reaches a kink of the attack, so this checks the algorithm itself: per-inversion model gradient, regularisers,
    quantile bounds, sign, Adam, ReduceLROnPlateau, clamp schedule, init seeds.
  * float32 (the experiment's dtype), 50 steps: the same quantities agree to TOL32 = 1e-5 of their scale (measured
    <= 3.4e-7) at every step until the first kink crossing of an inversion, if any; the losses agree at every step.
    The batched backward sums in another order (~1e-7 relative), so a quantity that sits within rounding of a
    non-differentiable point (a coordinate of |view - target|, a relu of the quantile bounds, the trend's |.|, a
    sign at 0) can land on the other side of it on one path: the same windows and loss, another subgradient (up to
    ~1% of the gradient's scale on a few hundred elements), after which the trajectories part. _compare checks that
    the first divergence is exactly that (windows and losses equal, gradients not), never at step 0.
  * full length, fake data: the scored sMAPE (eval.score_all.score_one) of the batched and sequential attacks agree
    within the sequential path's own spread: SMAPE_TOL_HOUSE per house, SMAPE_TOL_MEAN for the mean (see there).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import common
from attacks import aux_gradients, bench, pipeline, ts_inverse, ts_inverse_batch
from attacks.recording import load_recording
from eval import score_all
from eval.score_all import load_attack_output, score_one
from test_ts_inverse import LR, W, make_recording

TOL64, TOL32 = 1e-10, 1e-5
STEPS = 50
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs cuda")


# --------------------------------------------------------------------------- per-step equivalence

def _quantiles(seed: int, dtype, Q: int = 4):
    """A per-inversion quantile prediction (sorted, so the bounds terms are active)."""
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.rand(common.INPUT_LEN, Q, generator=g).sort(-1).values.to(dtype) for _ in range(2))


def _level2_recording(n: int, seed: int):
    """A level-2 recording whose C clips every house (half the smallest update norm), so clipping is exercised."""
    rec = make_recording(2, n, seed=seed)
    m = common.Model()
    m.load_state_dict(rec["global_model"])
    raw = torch.stack([common.local_update(m, rec["true_windows"][h], LR) for h in range(n)])
    C = 0.5 * float(raw.norm(dim=1).min())
    rec["C"] = C
    rec["server_view"] = torch.stack([common.clip(raw[h], C) for h in range(n)])
    return rec


def _problems(level: int, dtype):
    """(level, houses, [(state_dict, target, C, seed, quantiles)]): five houses of one recording at levels 1-2,
    two stacked level-3 recordings (n = 5, different weights and rounds) at level 3."""
    cast = lambda sd: {k: v.to(dtype) for k, v in sd.items()}   # noqa: E731
    if level == 1:
        rec = make_recording(1, 5, seed=1)
    elif level == 2:
        rec = _level2_recording(5, seed=1)
    if level in (1, 2):
        return level, 1, [(cast(rec["global_model"]), rec["server_view"][h].to(dtype), rec["C"], 100 + h,
                           _quantiles(h, dtype)) for h in range(5)]
    recs = [make_recording(3, 5, seed=1, rnd=1), make_recording(3, 5, seed=2, rnd=2)]
    return 3, 5, [(cast(r["global_model"]), ts_inverse.level3_views(r)[0].to(dtype), r["C"], 200 + i,
                   _quantiles(10 + i, dtype)) for i, r in enumerate(recs)]


def _record(rows):
    return lambda *a: rows.append([x.detach().clone() if torch.is_tensor(x) else x for x in a])


def _trajectories(level: int, dtype, device="cpu", cuda_graph=False, settings=None):
    """Per-step records of the sequential path (one invert per inversion) and the batched path (one invert_batched)."""
    level, H, probs = _problems(level, dtype)
    s = settings or ts_inverse.load_settings({"steps": STEPS})
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)                      # the init draws and the models in `dtype`
    try:
        seq, results_seq = [], []
        for sd, target, C, seed, q in probs:
            rows = []
            m = common.Model()
            m.load_state_dict(sd)
            results_seq.append(ts_inverse.invert(m, target, level, C, LR, H, W, s, seed, q, device, on_step=_record(rows)))
            seq.append(rows)
        bat = []
        results_bat = ts_inverse_batch.invert_batched([p[0] for p in probs], [p[1] for p in probs],
                                                      [p[2] for p in probs], level, H, W, s, [p[3] for p in probs],
                                                      [p[4] for p in probs], device, cuda_graph, on_step=_record(bat))
    finally:
        torch.set_default_dtype(old)
    return seq, bat, results_seq, results_bat


def _rel(a, c) -> float:
    a, c = a.cpu().double(), c.cpu().double()
    return float((a - c).abs().max() / a.abs().max())


def _compare(seq, bat, tol, allow_kinks):
    """Worst relative differences of loss, total, raw gradients and windows, step by step, until the first kink
    crossing (allow_kinks) of each inversion; returns (worst, {inversion: step of its first kink crossing}).

    A kink crossing is a step whose windows (entering the step) and losses agree to `tol` while the gradients do not
    (or an input gradient's sign differs): the same point and value but another (sub)gradient, which only a
    non-differentiable point can give (the L1 gradient distance, the relu bounds, the trend's |.|, a sign at 0).
    Step 0 (the same seeded init on both paths) must agree; after a crossing the trajectories may part."""
    worst, kinks = {}, {}
    for b, rows in enumerate(seq):
        for st, r in enumerate(rows):
            q = bat[st]
            assert r[0] == q[0] and r[1] == q[1] == st             # same restart and step
            sh = q[4][b].shape
            losses = {k: abs(float(r[i]) - float(q[i][b])) / abs(float(r[i])) for i, k in ((2, "grad_loss"), (3, "total"))}
            grads = {"input_grad": _rel(r[4].reshape(sh), q[4][b]), "target_grad": _rel(r[5].reshape(q[5][b].shape), q[5][b])}
            flip = bool((r[4].reshape(sh).cpu().sign() != q[4][b].cpu().sign()).any())
            assert max(losses.values()) <= tol, (b, st, losses)    # the same function value at every step
            if flip or max(grads.values()) > tol:
                assert allow_kinks, (b, st, grads, flip)
                assert st > 0, f"inversion {b}: the gradients differ already at step 0 ({grads})"
                prev = seq[b][st - 1], bat[st - 1]
                entering = max(_rel(prev[0][6].reshape(sh), prev[1][6][b]),
                               _rel(prev[0][7].reshape(prev[1][7][b].shape), prev[1][7][b]))
                assert entering <= tol, f"inversion {b}, step {st}: the windows differ before the gradients do"
                kinks[b] = st
                break
            windows = {"inputs": _rel(r[6].reshape(sh), q[6][b]), "targets": _rel(r[7].reshape(q[7][b].shape), q[7][b])}
            for k, v in {**losses, **grads, **windows}.items():
                worst[k] = max(worst.get(k, 0.0), v)
    assert worst and max(worst.values()) <= tol, worst
    return worst, kinks


@pytest.mark.parametrize("level", [1, 2, 3])
def test_per_step_float64_identical_algorithm(level):
    seq, bat, rs, rb = _trajectories(level, torch.float64)
    assert len(bat) == STEPS + 1 and all(len(r) == STEPS + 1 for r in seq)
    _compare(seq, bat, TOL64, allow_kinks=False)
    for a, b in zip(rs, rb):
        assert a["steps"] == b["steps"] and a["restart"] == b["restart"]
        assert torch.allclose(a["recon"], b["recon"], rtol=0, atol=TOL64)
        assert [t[0] for t in a["trace"]] == [t[0] for t in b["trace"]]


@pytest.mark.parametrize("level", [1, 2, 3])
def test_per_step_float32_until_a_kink_crossing(level):
    seq, bat, _, _ = _trajectories(level, torch.float32)
    _compare(seq, bat, TOL32, allow_kinks=True)


def test_restarts_keep_the_lowest_grad_loss_per_inversion():
    s = ts_inverse.load_settings({"steps": 12, "restarts": 3})
    _, _, rs, rb = _trajectories(1, torch.float64, settings=s)
    assert [r["restart"] for r in rs] == [r["restart"] for r in rb]
    for a, b in zip(rs, rb):
        assert abs(a["grad_loss"] - b["grad_loss"]) <= TOL64 * a["grad_loss"]
        assert torch.allclose(a["recon"], b["recon"], rtol=0, atol=TOL64)


@needs_cuda
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("level", [1, 2, 3])
def test_per_step_on_cuda(level, graph):
    """On the GPU: the batched path (eager, and replayed as a CUDA graph) against the sequential one on the GPU."""
    seq, bat, _, _ = _trajectories(level, torch.float64, "cuda", graph)
    _compare(seq, bat, TOL64, allow_kinks=False)
    seq, bat, _, _ = _trajectories(level, torch.float32, "cuda", graph)
    _compare(seq, bat, TOL32, allow_kinks=True)


# --------------------------------------------------------------------------- full length

# Percentage points (the grid's sMAPE is in %, on kWh). Derived from the SEQUENTIAL path alone, never from the
# batched-vs-sequential gap: the largest difference between any two of five full-length sequential runs of this test's
# recording (two unperturbed reruns, which differ because the inversion model's multi-threaded CPU training is not
# bit-reproducible, and three with the observed view moved by one float32 ulp per coordinate). README, "Attack speed",
# has every pairwise number.
SMAPE_TOL_HOUSE = 2.41   # max over sequential pairs of the largest per-house |difference|
SMAPE_TOL_MEAN = 0.41    # max over sequential pairs of |difference of the 5-house means|


def test_full_length_same_scored_smape(tmp_path):
    """The configured attack (20,000 steps per house) on a fake level-1 recording with 5 houses, through the
    whole pipeline (inversion model, parts, outputs), sequential and batched, scored by score_all.score_one."""
    _, p = make_recording(1, 5, tmp_path, seed=4)
    s = ts_inverse.load_settings({"aux_samples": 64, "inversion_model": {"epochs": 2}})
    assert ts_inverse.num_steps(s, W) == 20000
    ts_inverse.attack_recording(p, tmp_path / "seq", s, True, tmp_path / "aux", "cpu")
    ts_inverse_batch.attack_recordings([p], tmp_path / "bat", s, True, tmp_path / "aux", "cpu")
    rec = load_recording(p)
    rows = {m: score_one(rec, load_attack_output(ts_inverse.output_paths(p, tmp_path / m)[0]), "tsinverse",
                         "same_date")[0] for m in ("seq", "bat")}
    a = np.array([r["smape_attack"] for r in rows["seq"]])
    b = np.array([r["smape_attack"] for r in rows["bat"]])
    blind = np.array([r["smape_blind"] for r in rows["seq"]])
    assert np.abs(a - b).max() <= SMAPE_TOL_HOUSE, (a, b)
    assert abs(a.mean() - b.mean()) <= SMAPE_TOL_MEAN, (a, b)
    assert (a < blind).all() and (b < blind).all()                  # both attacks work, not just agree


# --------------------------------------------------------------------------- recordings: parts, resume, timing

TINY = {"steps": 6, "aux_samples": 16, "inversion_model": {"epochs": 1}}


def _parts(out, p):
    d = ts_inverse.output_paths(p, out)[2]
    return {f.name: torch.load(f, weights_only=True) for f in sorted(d.glob("house_*.pt")) + sorted(d.glob("level3.pt"))}


def test_batched_writes_the_same_parts_and_outputs(tmp_path):
    s = ts_inverse.load_settings(TINY)
    paths = [make_recording(1, 3, tmp_path, seed=1)[1], make_recording(3, 2, tmp_path, seed=2, rnd=1)[1],
             make_recording(3, 2, tmp_path, seed=3, rnd=2)[1]]
    for p in paths:
        ts_inverse.attack_recording(p, tmp_path / "seq", s, True, tmp_path / "aux", "cpu")
    diags = ts_inverse_batch.attack_recordings(paths, tmp_path / "bat", s, True, tmp_path / "aux", "cpu")
    for p, d in zip(paths, diags):
        a = load_attack_output(ts_inverse.output_paths(p, tmp_path / "seq")[0])
        b = load_attack_output(ts_inverse.output_paths(p, tmp_path / "bat")[0])
        assert a.shape == b.shape and torch.allclose(a, b, atol=TOL32)
        ds = json.loads(ts_inverse.output_paths(p, tmp_path / "seq")[1].read_text())
        assert d["fingerprint"] == ds["fingerprint"] and d["seeds"] == ds["seeds"]
        assert [i["init_seed"] for i in d["inversions"]] == [i["init_seed"] for i in ds["inversions"]]
        ps, pb = _parts(tmp_path / "seq", p), _parts(tmp_path / "bat", p)
        assert ps.keys() == pb.keys()
        for k in ps:
            assert set(ps[k]) == set(pb[k])                         # the same contents
            assert pb[k]["mode"] == "batched" and ps[k]["mode"] == "sequential"
            assert pb[k]["steps"] == ps[k]["steps"] == 6 and pb[k]["wall_s"] > 0 and ps[k]["wall_s"] > 0
    l3 = _parts(tmp_path / "bat", paths[1])["level3.pt"]
    assert l3["batch"] == 2                                         # the two n = 2 level-3 recordings together
    assert _parts(tmp_path / "bat", paths[0])["house_0.pt"]["batch"] == 3


def test_batched_resumes_and_skips_finished_members(tmp_path, monkeypatch):
    s = ts_inverse.load_settings(TINY)
    p = make_recording(1, 3, tmp_path, seed=1)[1]
    l3 = [make_recording(3, 2, tmp_path, seed=2, rnd=1)[1], make_recording(3, 2, tmp_path, seed=3, rnd=2)[1]]
    ts_inverse.attack_recording(p, tmp_path / "seq", s, True, tmp_path / "aux", "cpu")
    ts_inverse.attack_recording(l3[0], tmp_path / "seq", s, True, tmp_path / "aux", "cpu")
    out = tmp_path / "bat"
    # As if interrupted: house 1's part and the first level-3 part exist, nothing else.
    for src, name in ((p, "house_1.pt"), (p, "inversion_model.pt"), (l3[0], "level3.pt")):
        d = ts_inverse.output_paths(src, out)[2]
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(ts_inverse.output_paths(src, tmp_path / "seq")[2] / name, d / name)
    sizes = []
    real = ts_inverse_batch.invert_batched
    monkeypatch.setattr(ts_inverse_batch, "invert_batched", lambda models, *a, **k: sizes.append(len(models)) or real(models, *a, **k))
    ts_inverse_batch.attack_recordings([p, *l3], out, s, True, tmp_path / "aux", "cpu")
    assert sizes == [2, 1]                                          # houses 0 and 2; the second level-3 recording
    assert _parts(out, p)["house_1.pt"]["mode"] == "sequential"     # reused, not redone
    sizes.clear()
    ts_inverse_batch.attack_recordings([p, *l3], out, s, True, tmp_path / "aux", "cpu")
    assert sizes == []                                              # all finished: skipped


def test_batched_trains_the_inversion_model_once_per_recording(tmp_path, monkeypatch):
    calls = []
    real = ts_inverse.train_inversion_model
    monkeypatch.setattr(ts_inverse, "train_inversion_model", lambda *a, **k: calls.append(1) or real(*a, **k))
    _, p = make_recording(1, 20, tmp_path)
    d = ts_inverse_batch.attack_recordings([p], tmp_path / "o", ts_inverse.load_settings({**TINY, "steps": 3}),
                                           True, None, "cpu")[0]
    assert len(d["inversions"]) == 20 and len(calls) == 1


def test_cli_batched_flag(tmp_path):
    _, p = make_recording(1, 2, tmp_path)
    args = ["--recording", str(p), "--out", str(tmp_path / "o"), "--steps", "3", "--aux-samples", "16",
            "--epochs", "1", "--device", "cpu"]
    assert ts_inverse.main([*args, "--batched"]) == 0
    assert _parts(tmp_path / "o", p)["house_0.pt"]["mode"] == "batched"
    with pytest.raises(SystemExit):
        ts_inverse.main([*args, "--max-batch", "2"])               # batch options need --batched


def test_waiting_for_an_inversion_model_that_never_comes_fails_cleanly(tmp_path):
    _, p = make_recording(1, 2, tmp_path)
    stop = tmp_path / "trainer_finished"
    stop.touch()
    res = ts_inverse_batch.attack_recordings([p], tmp_path / "o", ts_inverse.load_settings(TINY), True, None, "cpu",
                                             inversion="wait", poll_s=0.01, stop_file=stop)
    assert res == [None]


def test_bench_runs(tmp_path):
    r = bench.bench(n=3, steps=3, device="cpu")
    assert r["sequential"]["ms_per_house_step"] > 0 and r["batched"]["speedup"] > 0
    assert "TS-Inverse speed" in bench.report(r)


# --------------------------------------------------------------------------- sharding and workers

def _names(k):
    out = []
    for level in (1, 2, 3):
        for n in (5, 10, 20):
            for nb in range(3):
                for r in (1, 2, 3):
                    out.append(Path(f"L{level}_eps{'0' if level == 1 else '1'}_n{n}_nb{nb}_r{r}.pt"))
    return out[:k]


@pytest.mark.parametrize("N", [1, 2, 3, 4])
def test_shards_cover_every_recording_exactly_once(N):
    recs = _names(81)
    shards = [pipeline.shard_recordings(recs, i, N) for i in range(N)]
    names = [p.name for s in shards for p in s]
    assert sorted(names) == sorted(p.name for p in recs) and len(names) == len(set(names))
    assert shards == [pipeline.shard_recordings(list(reversed(recs)), i, N) for i in range(N)]   # order-free
    assert max(map(len, shards)) - min(map(len, shards)) <= 1
    with pytest.raises(ValueError):
        pipeline.shard_recordings(recs, N, N)
    assert pipeline.shard_aux_cache("aux", 0, 1) == Path("aux")
    assert len({pipeline.shard_aux_cache("aux", i, N) for i in range(N)}) == N


@pytest.mark.parametrize("workers", [1, 2, 3])
def test_workers_get_disjoint_recordings_and_level3_stays_grouped(workers):
    recs = _names(81)
    groups = pipeline.assign_workers(recs, workers)
    names = [p.name for g in groups for p in g]
    assert sorted(names) == sorted(p.name for p in recs) and len(names) == len(set(names))
    for n in (5, 10, 20):                                          # one batch per n: on one worker
        l3 = [k for k, g in enumerate(groups) for p in g if pipeline.level_and_n(p) == (3, n)]
        assert len(set(l3)) == 1
    assert pipeline.assign_workers(recs, workers) == groups


def test_score_all_refuses_while_outputs_are_missing(tmp_path, capsys):
    recs, out = tmp_path / "recordings", tmp_path / "attack_outputs"
    recs.mkdir()
    paths = [make_recording(1, 2, recs, rnd=r)[1] for r in (1, 2)]
    ts_inverse.main(["--recording", str(paths[0]), "--out", str(out), "--no-inversion-model", "--steps", "2"])
    args = ["--recordings", str(recs), "--attacks", str(out), "--out", str(tmp_path / "res")]
    assert score_all.missing_outputs(recs, out) == [(paths[1].stem, "tsinverse")]
    with pytest.raises(SystemExit) as e:
        score_all.main(args)
    assert e.value.code == 2 and "1 attack outputs missing" in capsys.readouterr().err
    assert not (tmp_path / "res").exists()
    score_all.main([*args, "--only", paths[0].stem])               # only the finished one is expected
    score_all.main([*args, "--allow-missing"])
    assert (tmp_path / "res" / "summary.md").exists()


def test_parallel_pipeline_end_to_end(tmp_path, monkeypatch):
    """attacks.pipeline --workers 2: real processes (1 trainer + 2 TS-Inverse workers) with tiny settings, from a
    config.yaml in the working directory. Every output is made, equals the sequential path's, and the aux sets
    are gone."""
    cfg = common.load_config()
    cfg["attacks"]["ts_inverse"].update(steps=4, aux_samples=16)
    cfg["attacks"]["ts_inverse"]["inversion_model"]["epochs"] = 1
    cfg["attacks"]["learned_inverter"].update(epochs=1, aux_samples=16)
    work = tmp_path / "work"
    work.mkdir()
    (work / "config.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.chdir(work)
    rec_dir = tmp_path / "recordings"
    rec_dir.mkdir()
    paths = [make_recording(1, 2, rec_dir, seed=1, rnd=1)[1], make_recording(3, 2, rec_dir, seed=2, rnd=1)[1],
             make_recording(3, 2, rec_dir, seed=3, rnd=2)[1]]
    out, aux = tmp_path / "attack_outputs", tmp_path / "aux"
    res = pipeline.attack_parallel(paths, out, aux, "cpu", workers=2, poll_s=0.2)
    assert res["failed"] == {"tsinverse": [], "inverter": []}
    assert sorted(n for g in res["workers"] for n in g) == sorted(p.name for p in paths)
    for p in paths:
        assert pipeline.attack_done(p, out, "tsinverse") and pipeline.attack_done(p, out, "inverter")
        assert not list(aux.glob(f"{p.stem}__aux_*.pt"))
    s = ts_inverse.load_settings()
    assert s["steps"] == 4                                         # the working directory's config.yaml
    for p in paths:
        ts_inverse.attack_recording(p, tmp_path / "seq", s, True, tmp_path / "aux_seq", "cpu")
        a = load_attack_output(ts_inverse.output_paths(p, tmp_path / "seq")[0])
        b = load_attack_output(ts_inverse.output_paths(p, out)[0])
        assert torch.allclose(a, b, atol=TOL32)
    assert _parts(out, paths[1])["level3.pt"]["batch"] == 2       # both level-3 recordings in one batch
    # A second run finds everything done and starts no process.
    res = pipeline.attack_parallel(paths, out, aux, "cpu", workers=2, poll_s=0.2)
    assert res["ran"] == [] and res["workers"] == []
