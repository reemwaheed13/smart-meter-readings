"""TS-Inverse speed on this runtime: python -m attacks.bench [--n 20] [--steps 500] [--device auto]

One synthetic level-1 recording with n houses (a random model and random windows, no data needed, so it runs on the
real-data runtime too), attacked for `steps` steps per house:

  sequential   ts_inverse.invert, one house after another (the old path)
  batched      ts_inverse_batch.invert_batched, all n houses in one optimisation
  CUDA graphs  the same, with the batched step captured as a CUDA graph (cuda only)

Prints ms per step (per house-step, so the paths compare directly) and the speedup over sequential. The full
attack uses the configured settings (regularisers, quantile bounds, sign, clamp); only the step count is cut. A
benchmark only: nothing is written, and these numbers are not the experiment's.
"""
from __future__ import annotations

import argparse
import sys
import time

import torch

import common
from attacks import aux_gradients, ts_inverse, ts_inverse_batch

LR = 0.1


def synthetic_recording(n: int, W: int = 4, seed: int = 0, Q: int = 4):
    """(state_dict, targets [n, P], quantiles per house): random weights and windows, level 1."""
    g = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        m = common.Model()
    targets = torch.stack([common.local_update(m, torch.rand(W, 96, generator=g), LR) for _ in range(n)])
    qs = [tuple(torch.rand(common.INPUT_LEN, Q, generator=g).sort(-1).values for _ in range(2)) for _ in range(n)]
    return m.state_dict(), targets, qs


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def bench(n: int = 20, steps: int = 500, device: str = "auto", sequential: bool = True,
          cuda_graph: bool | None = None, W: int = 4) -> dict:
    """Times the paths; returns {"sequential"|"batched"|"cuda_graph": {"s", "ms_per_house_step", ...}}."""
    dev = aux_gradients.attack_device(device)
    settings = ts_inverse.load_settings({"steps": steps})
    sd, targets, qs = synthetic_recording(n, W)
    seeds = [1000 + h for h in range(n)]
    house_steps = n * (steps + 1)
    out = {"device": aux_gradients.device_name(dev), "n": n, "steps": steps}
    if dev.type == "cuda":
        out["gpu"] = torch.cuda.get_device_name(0)

    # A short warm-up of each path (allocator, kernels), not timed.
    warm = ts_inverse.load_settings({"steps": 5})
    model = common.Model()
    model.load_state_dict(sd)
    ts_inverse.invert(model, targets[0], 1, None, LR, 1, W, warm, seeds[0], qs[0], dev)
    ts_inverse_batch.invert_batched([sd] * n, list(targets), [None] * n, 1, 1, W, warm, seeds, qs, dev)

    modes = [("batched", False)]
    if cuda_graph is None:
        cuda_graph = dev.type == "cuda"
    if cuda_graph:
        modes.append(("cuda_graph", True))

    def run_batched():
        for name, graph in modes:
            try:
                _sync(dev)
                t0 = time.perf_counter()
                ts_inverse_batch.invert_batched([sd] * n, list(targets), [None] * n, 1, 1, W, settings, seeds, qs,
                                                dev, cuda_graph=graph)
                _sync(dev)
                s = time.perf_counter() - t0
            except Exception as e:                          # e.g. a capture failure: report, do not hide
                out[name] = {"error": f"{type(e).__name__}: {e}"}
                continue
            if "s" not in out.get(name, {}) or s < out[name]["s"]:
                out[name] = {"s": s, "ms_per_batched_step": 1e3 * s / (steps + 1),
                             "ms_per_house_step": 1e3 * s / house_steps}

    # Batched before and after the sequential run, the faster kept: CPU clocks drift under a long load.
    run_batched()
    if sequential:
        _sync(dev)
        t0 = time.perf_counter()
        for h in range(n):
            ts_inverse.invert(model, targets[h], 1, None, LR, 1, W, settings, seeds[h], qs[h], dev)
        _sync(dev)
        s = time.perf_counter() - t0
        out["sequential"] = {"s": s, "ms_per_house_step": 1e3 * s / house_steps}
        run_batched()
    if "sequential" in out:
        for name, _ in modes:
            if "s" in out[name]:
                out[name]["speedup"] = out["sequential"]["s"] / out[name]["s"]
    return out


def report(r: dict) -> str:
    lines = [f"TS-Inverse speed, {r['device']}" + (f" ({r['gpu']})" if "gpu" in r else "")
             + f": one level-1 recording, n = {r['n']} houses, {r['steps']} steps per house"]
    for name in ("sequential", "batched", "cuda_graph"):
        if name not in r:
            continue
        v = r[name]
        if "error" in v:
            lines.append(f"  {name:11s} FAILED: {v['error']}")
            continue
        extra = f", {v['ms_per_batched_step']:.2f} ms per batched step" if "ms_per_batched_step" in v else ""
        sp = f", speedup {v['speedup']:.1f}x" if "speedup" in v else ""
        lines.append(f"  {name:11s} {v['s']:7.1f} s   {v['ms_per_house_step']:.3f} ms per house-step{extra}{sp}")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m attacks.bench", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--device", default="auto", choices=list(aux_gradients.DEVICES))
    p.add_argument("--no-sequential", action="store_true", help="time only the batched path(s)")
    p.add_argument("--cuda-graphs", choices=["auto", "on", "off"], default="auto",
                   help="also time the CUDA-graph path (auto: on cuda)")
    a = p.parse_args(argv)
    graph = {"auto": None, "on": True, "off": False}[a.cuda_graphs]
    print(report(bench(a.n, a.steps, a.device, not a.no_sequential, graph)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
