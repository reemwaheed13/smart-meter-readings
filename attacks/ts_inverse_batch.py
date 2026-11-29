# SPDX-License-Identifier: CC-BY-SA-4.0
#
# The TS-Inverse attack loop ported in attacks/ts_inverse.py (from https://github.com/Capsar/ts-inverse,
# Capsar, CC BY-SA 4.0; Meijer et al., IEEE SaTML 2025, arXiv:2503.20952), run for many independent inversions
# at once. Licensed under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/); see LICENSE-THIRD-PARTY.
"""TS-Inverse, batched: many independent inversions of the same shape in one optimisation.

The same attack as attacks/ts_inverse.invert (the sequential path), only faster: the model is tiny (P = 10,416),
so one sequential step is mostly per-step overhead (kernel launches, Python), not compute. Here B inversions share
every step:

  levels 1-2: the n houses of one recording (one model, n observed updates);
  level 3:    level-3 recordings with the same n from different runs (eps, k) and rounds (B different models).

Nothing about the attack changes. Each inversion b keeps:
  * its own model gradient: torch.func.functional_call + grad, vmapped over the inversions (and over the fake
    houses of a level-3 inversion), the same flat update as common.local_update (+ common.clip at levels 2-3);
  * its own L1 gradient distance, periodicity, trend and quantile-bounds terms (bounds from its own
    inversion-model prediction), summed into its own total;
  * its own gradients: the batch backpropagates sum_b total_b, and inversion b's windows enter only total_b, so
    each gets exactly d total_b / d windows_b; the input gradient's sign is taken per element as before;
  * its own Adam state and step size: Adam is elementwise, so one stacked Adam with a per-inversion learning rate
    is B independent Adams (the update is written as torch.optim.Adam's own single-tensor formula);
  * its own ReduceLROnPlateau: one real torch scheduler per inversion, stepped on its own total;
  * its own clamp schedule (every clamp_every-th step, as before), init seed (drawn on CPU, as before), steps
    (ts_inverse.num_steps) and restarts (the lowest-gradient-loss restart is kept per inversion).

So a batched inversion follows the sequential one step for step; they differ only by float32 rounding (the vmapped
kernels sum in another order), see tests/test_ts_inverse_batch.py for the measured differences.

CUDA graphs (cuda_graph=True, cuda only, off by default): one batched step (gradients, sign, Adam) is captured once
and replayed; the clamp and the schedulers stay outside the graph. Only used once tests/test_ts_inverse_batch.py's
GPU equivalence tests have passed on the runtime.

Entry points: attack_recordings (attacks.ts_inverse --batched), used by attacks.pipeline and the notebooks.
"""
from __future__ import annotations

import time
import warnings
from collections import defaultdict
from pathlib import Path

import torch
from torch.func import functional_call, grad, vmap

import common
from attacks import aux_gradients
from attacks import ts_inverse as T

L_IN, L_OUT = T.L_IN, T.L_OUT
# torch.optim.Adam's defaults, which ts_inverse.invert uses.
BETA1, BETA2, ADAM_EPS = 0.9, 0.999, 1e-8
_NAMES = [k for k, _ in common.Model().named_parameters()]   # flat order = state_dict order (common.flatten)


# --------------------------------------------------------------------------- batched views (model gradients)

def _house_update(base, params: dict, windows: torch.Tensor) -> torch.Tensor:
    """common.local_update for one house: the gradient of the mean MSE over its windows [W, 96], flat [P]."""
    def loss(p):
        return common.loss_fn(functional_call(base, p, (windows[:, :L_IN],)), windows[:, L_IN:])
    g = grad(loss)(params)
    return torch.cat([g[k].reshape(-1) for k in _NAMES])


def batched_views(base, params: dict, windows: torch.Tensor, level: int, C: torch.Tensor | None) -> torch.Tensor:
    """The views the fake windows would produce, for B inversions at once (ts_inverse.fake_view, batched).
    params: {name: [B, ...]} the recorded weights of each inversion; windows [B, H, W, 96]; C [B] (levels 2-3).
    Levels 1-2 (H = 1): each inversion's house update, clipped at level 2. Level 3: the mean over the H fake houses
    of clip(update, C). Returns [B, P]."""
    per_house = vmap(lambda p, w: _house_update(base, p, w), in_dims=(None, 0))   # over the H houses
    g = vmap(per_house, in_dims=(0, 0))(params, windows)                           # [B, H, P]
    if level != 1:
        norm = torch.linalg.vector_norm(g, dim=-1, keepdim=True)                   # common.clip, per house
        g = g * torch.clamp(C.view(-1, 1, 1) / (norm + 1e-12), max=1.0)
    return g.mean(1) if level == 3 else g[:, 0]


# --------------------------------------------------------------------------- batched regularisers

def periodicity(seq: torch.Tensor, period: int) -> torch.Tensor:
    """ts_inverse.periodicity per inversion. seq [B, K, 96] -> [B]."""
    return (seq[:, :, :-period] - seq[:, :, period:]).abs().mean((1, 2))


def trend_l1(seq: torch.Tensor) -> torch.Tensor:
    """ts_inverse.trend_l1 per inversion (trend without gradient, as theirs). seq [B, K, 96] -> [B]."""
    with torch.no_grad():
        t = torch.arange(seq.shape[2], dtype=seq.dtype, device=seq.device).view(1, 1, -1)
        tc = t - t.mean()
        mean = seq.mean(dim=2, keepdim=True)
        beta = (tc * (seq - mean)).sum(dim=2, keepdim=True) / (tc ** 2).sum()
        trend = beta * tc + mean
    return (seq - trend).abs().mean((1, 2))


def bounds(seq: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """ts_inverse.bounds per inversion. seq [B, K, L], q [B, L, Q] (each inversion's own prediction) -> [B]."""
    loss = seq.new_zeros(seq.shape[0])
    Q = q.shape[-1]
    for j in range(Q // 2):
        lower, upper = q[:, :, j].unsqueeze(1), q[:, :, Q - 1 - j].unsqueeze(1)
        loss = loss + torch.relu(seq - upper).mean((1, 2)) + torch.relu(lower - seq).mean((1, 2))
    return loss / 2


def regulariser(xin: torch.Tensor, xtar: torch.Tensor, settings: dict, q: tuple | None) -> torch.Tensor:
    """ts_inverse.regulariser per inversion (same terms, same order). xin, xtar [B, K, 48] -> [B]."""
    seq = torch.cat([xin, xtar], 2)
    r = xin.new_zeros(xin.shape[0])
    if settings["trend_weight"]:
        r = r + float(settings["trend_weight"]) * trend_l1(seq)
    if settings["periodicity_weight"]:
        r = r + float(settings["periodicity_weight"]) * periodicity(seq, L_OUT)
    if q is not None:
        if settings["bounds_weight_inputs"]:
            r = r + float(settings["bounds_weight_inputs"]) * bounds(xin, q[0])
        if settings["bounds_weight_targets"]:
            r = r + float(settings["bounds_weight_targets"]) * bounds(xtar, q[1])
    return r


# --------------------------------------------------------------------------- one batched step

class _Problem:
    """What the step needs, on the device: weights, targets, C, quantiles."""

    def __init__(self, models: list[dict], targets: list, Cs: list, quantiles: list | None, level: int,
                 houses: int, W: int, settings: dict, device: torch.device):
        self.device, self.level, self.H, self.W, self.settings = device, level, houses, W, settings
        self.params = {k: torch.stack([m[k] for m in models]).to(device) for k in _NAMES}
        self.target = torch.stack(list(targets)).to(device=device, dtype=self.params[_NAMES[0]].dtype)
        self.base = common.Model().to(device=device, dtype=self.target.dtype)
        self.C = None if level == 1 else torch.tensor([float(c) for c in Cs], dtype=self.target.dtype, device=device)
        self.q = None if quantiles is None else (torch.stack([q[0] for q in quantiles]).to(device),
                                                 torch.stack([q[1] for q in quantiles]).to(device))

    def windows(self, xin, xtar):
        return torch.cat([xin, xtar], 2).view(xin.shape[0], self.H, self.W, -1)

    def grad_loss(self, xin, xtar):
        v = batched_views(self.base, self.params, self.windows(xin, xtar), self.level, self.C)
        return (v - self.target).abs().sum(-1)

    def losses_and_grads(self, xin, xtar):
        gl = self.grad_loss(xin, xtar)
        total = gl + regulariser(xin, xtar, self.settings, self.q)
        gin, gtar = torch.autograd.grad(total.sum(), [xin, xtar])
        return gl, total, gin, gtar


def _adam_(x, g, m, v, step_size_neg, bc2_sqrt):
    """torch.optim.Adam's single-tensor update (no weight decay, no amsgrad), with step_size_neg = -lr_b / bc1 per
    inversion ([B, 1, 1]): x + (step_size_neg * m) / denom is addcdiv_(m, denom, value=-step_size) term for term."""
    m.lerp_(g, 1 - BETA1)
    v.mul_(BETA2).addcmul_(g, g, value=1 - BETA2)
    denom = (v.sqrt() / bc2_sqrt).add_(ADAM_EPS)
    x.addcdiv_(m * step_size_neg, denom)


class _Graph:
    """One batched step (losses, gradients, sign, Adam) captured as a CUDA graph and replayed."""

    def __init__(self, prob: _Problem, xin, xtar, state, sign: bool):
        self.prob, self.sign = prob, sign
        self.xin, self.xtar, self.state = xin, xtar, state
        dev = xin.device
        self.step_size = torch.zeros(xin.shape[0], 1, 1, device=dev, dtype=xin.dtype)
        self.bc2_sqrt = torch.ones((), device=dev, dtype=xin.dtype)
        saved = [t.detach().clone() for t in (xin, xtar, *state)]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):                       # warm-up, as torch.cuda.graphs requires
            for _ in range(3):
                self._body()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = self._body()
        with torch.no_grad():                            # undo the warm-up steps
            for t, v in zip((xin, xtar, *state), saved):
                t.copy_(v)

    def _body(self):
        gl, total, gin, gtar = self.prob.losses_and_grads(self.xin, self.xtar)
        gin_used = gin.sign() if self.sign else gin
        m_in, v_in, m_tar, v_tar = self.state
        with torch.no_grad():
            _adam_(self.xin, gin_used, m_in, v_in, self.step_size, self.bc2_sqrt)
            _adam_(self.xtar, gtar, m_tar, v_tar, self.step_size, self.bc2_sqrt)
        return gl.detach(), total.detach(), gin, gtar

    def step(self, step_size_neg: torch.Tensor, bc2_sqrt: float):
        self.step_size.copy_(step_size_neg)
        self.bc2_sqrt.fill_(bc2_sqrt)
        self.graph.replay()
        return self.out


def _schedulers(B: int, settings: dict, steps: int):
    """One real ReduceLROnPlateau per inversion, each on a stand-in optimiser whose lr is that inversion's."""
    opts, scheds = [], []
    for _ in range(B):
        o = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=float(settings["lr"]))
        opts.append(o)
        scheds.append(torch.optim.lr_scheduler.ReduceLROnPlateau(
            o, mode="min", factor=float(settings["lr_decay_factor"]),
            patience=max(1, steps // int(settings["lr_patience_divisor"]))))
    return opts, scheds


def invert_batched(models: list[dict], targets: list, Cs: list, level: int, houses: int, windows_per_house: int,
                   settings: dict, seeds: list[int], quantiles: list | None = None,
                   device: str | torch.device = "cpu", cuda_graph: bool = False, on_step=None) -> list[dict]:
    """ts_inverse.invert for B independent inversions at once, all with the same level, houses and windows.

    models: B state_dicts (the recorded weights; the same one B times for the houses of one recording); targets:
    B observed views [P]; Cs: B clipping norms (ignored at level 1); seeds: B init seeds (inversion b's restart r
    draws its init from torch.Generator().manual_seed(seeds[b] + r), on CPU, as invert does); quantiles: B
    (inputs [48, Q], targets [48, Q]) predictions or None. Returns B dicts like invert's: recon [houses, W, 96] on
    CPU, grad_loss, trace, restart, steps.

    on_step (tests only): called after every step as on_step(restart, step, grad_loss [B], total [B], input_grad,
    target_grad, inputs, targets), the gradients before the sign ([B, K, 48]), the windows after update and clamp."""
    dev = torch.device(device)
    if cuda_graph and dev.type != "cuda":
        raise ValueError("cuda_graph needs a cuda device")
    B, H, W = len(models), houses, windows_per_house
    if not (len(targets) == len(Cs) == len(seeds) == B) or (quantiles is not None and len(quantiles) != B):
        raise ValueError("models, targets, Cs, seeds (and quantiles) must have one entry per inversion")
    K = H * W
    steps = T.num_steps(settings, K)
    log_every = max(1, steps // 200)
    clamp_every = int(settings["clamp_every"])
    sign = bool(settings["sign_input_grads"])
    prob = _Problem(models, targets, Cs, quantiles, level, H, W, settings, dev)
    best = [None] * B
    for restart in range(int(settings["restarts"])):
        gens = [torch.Generator().manual_seed(int(s) + restart) for s in seeds]
        xin0, xtar0 = [], []
        for g in gens:                                   # invert's draw order: inputs, then targets
            xin0.append(torch.rand(K, L_IN, generator=g))
            xtar0.append(torch.rand(K, L_OUT, generator=g))
        xin = torch.stack(xin0).to(dev).requires_grad_(True)
        xtar = torch.stack(xtar0).to(dev).requires_grad_(True)
        state = [torch.zeros_like(xin), torch.zeros_like(xin), torch.zeros_like(xtar), torch.zeros_like(xtar)]
        opts, scheds = _schedulers(B, settings, steps)
        lrs = [float(settings["lr"])] * B
        graph = _Graph(prob, xin, xtar, state, sign) if cuda_graph else None
        traces = [[] for _ in range(B)]
        for step in range(steps + 1):
            t = step + 1                                 # Adam's step count
            bc1, bc2 = 1 - BETA1 ** t, 1 - BETA2 ** t
            step_size_neg = torch.tensor([-(lr / bc1) for lr in lrs], dtype=xin.dtype).view(B, 1, 1)
            if graph is not None:
                gl, total, gin, gtar = graph.step(step_size_neg.to(dev, non_blocking=True), bc2 ** 0.5)
            else:
                gl, total, gin, gtar = prob.losses_and_grads(xin, xtar)
                with torch.no_grad():
                    _adam_(xin, gin.sign() if sign else gin, state[0], state[1], step_size_neg.to(dev), bc2 ** 0.5)
                    _adam_(xtar, gtar, state[2], state[3], step_size_neg.to(dev), bc2 ** 0.5)
            if step % clamp_every == 0:
                with torch.no_grad():
                    xin.clamp_(0, 1)
                    xtar.clamp_(0, 1)
            if on_step is not None:
                on_step(restart, step, gl.detach(), total.detach(), gin, gtar, xin.detach(), xtar.detach())
            totals = total.tolist()
            with warnings.catch_warnings():              # the stand-in optimisers never step
                warnings.simplefilter("ignore")
                for b in range(B):
                    scheds[b].step(totals[b])
            lrs = [o.param_groups[0]["lr"] for o in opts]
            if step % log_every == 0 or step == steps:
                gls = gl.tolist()
                for b in range(B):
                    traces[b].append([step, gls[b], totals[b]])
        with torch.no_grad():
            xin_d, xtar_d = xin.detach(), xtar.detach()
        recon = torch.cat([xin_d, xtar_d], 2).view(B, H, W, -1)
        final = prob.grad_loss(xin_d, xtar_d).detach().tolist()
        for b in range(B):
            if best[b] is None or final[b] < best[b]["grad_loss"]:
                best[b] = {"recon": recon[b].cpu().clone(), "grad_loss": float(final[b]), "trace": traces[b],
                           "restart": restart, "steps": steps}
        del graph
    return best


# --------------------------------------------------------------------------- recordings

def _run_jobs(items: list[tuple[dict, dict]], settings: dict, dev: torch.device, cuda_graph: bool) -> None:
    """One batched optimisation over (ctx, job) pairs of the same level, houses and windows; writes each part."""
    ctx0, job0 = items[0]
    level, H, W = job0["level"], job0["houses"], ctx0["W"]
    qs = [j["quantiles"] for _, j in items]
    if any(q is None for q in qs) and not all(q is None for q in qs):
        raise ValueError("a batch mixes inversions with and without the inversion model")
    t0 = time.perf_counter()
    res = invert_batched([c["rec"]["global_model"] for c, _ in items], [j["target"] for _, j in items],
                         [j["C"] for _, j in items], level, H, W, settings, [j["init_seed"] for _, j in items],
                         None if qs[0] is None else qs, dev, cuda_graph)
    wall = time.perf_counter() - t0
    for (ctx, job), r in zip(items, res):
        T.save_part(ctx, job, r, wall, mode="batched", batch=len(items))
    steps = res[0]["steps"]
    print(f"    batch of {len(items)} x {steps + 1} steps: {wall:.1f}s, {1e3 * wall / (steps + 1):.2f} ms per batched "
          f"step, {1e3 * wall / ((steps + 1) * len(items)):.3f} ms per inversion-step", flush=True)


def _chunks(xs: list, size: int) -> list[list]:
    return [xs] if not size or size <= 0 else [xs[i:i + size] for i in range(0, len(xs), size)]


def attack_recordings(paths: list, out: str | Path, settings: dict, use_inversion: bool = True,
                      aux_cache: str | Path | None = None, device: str | None = "auto", inversion: str = "train",
                      cuda_graph: bool = False, max_batch: int = 0, poll_s: float = 5.0,
                      stop_file: str | Path | None = None) -> list[dict | None]:
    """TS-Inverse on several recordings, batched; the same parts and outputs as ts_inverse.attack_recording.

    Levels 1-2: each recording's unfinished houses in one batch (chunks of max_batch if > 0), then its outputs.
    Level 3: the unfinished level-3 recordings grouped by n (and windows per house), each group one batch (chunks of
    max_batch), then their outputs. Finished recordings and inversions whose part exists are skipped, so a re-run
    after an interruption redoes only the missing batch members. inversion: "train" or "wait" (ts_inverse.prepare,
    with poll_s and stop_file). A recording that fails (e.g. its inversion model never arrives) is reported and
    skipped; the others go on. Returns the diagnostics of every recording in the order given, None where it failed."""
    dev = aux_gradients.attack_device(device)
    print(f"attack device: {aux_gradients.device_name(dev)}, batched" + (", CUDA graphs" if cuda_graph else ""),
          flush=True)
    diags, level3 = {str(p): None for p in paths}, defaultdict(list)

    def failed(what, e):
        print(f"[{what}] !!! FAILED: {type(e).__name__}: {e}", flush=True)

    for p in paths:
        try:
            ctx = T.prepare(p, out, settings, use_inversion, aux_cache, dev, inversion=inversion, poll_s=poll_s,
                            stop_file=stop_file)
        except Exception as e:
            failed(Path(p).stem, e)
            continue
        if ctx["done"] is not None:
            diags[str(p)] = ctx["done"]
            continue
        if ctx["level"] == 3:
            level3[(ctx["n"], ctx["W"])].append(ctx)
            continue
        jobs = T.pending(ctx)
        for chunk in _chunks(jobs, max_batch):
            _run_jobs([(ctx, j) for j in chunk], settings, dev, cuda_graph)
        diags[str(p)] = T.finish(ctx)
        del ctx
    for (n, _W), ctxs in sorted(level3.items()):
        items = [(c, j) for c in ctxs for j in T.pending(c)]
        for chunk in _chunks(items, max_batch):
            print(f"level 3, n = {n}: {len(chunk)} recordings in one batch", flush=True)
            _run_jobs(chunk, settings, dev, cuda_graph)
        for c in ctxs:
            diags[str(c["path"])] = T.finish(c)
    return [diags[str(p)] for p in paths]
