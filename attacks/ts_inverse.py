# SPDX-License-Identifier: CC-BY-SA-4.0
#
# This file contains code ported and adapted from TS-Inverse:
#   https://github.com/Capsar/ts-inverse  (Capsar, CC BY-SA 4.0)
#   Meijer et al., "TS-Inverse: A Gradient Inversion Attack Tailored for Federated Time Series
#   Forecasting Models", IEEE SaTML 2025, arXiv:2503.20952.
# Ported: the attack loop (L1 gradient matching, Adam, sign of the input gradients, clamping every
# 2nd step, ReduceLROnPlateau), the periodicity / trend / quantile-bounds regularisers, the quantile
# inversion model (residual blocks) and its pinball-loss training. Changes are listed in README.md
# ("TS-Inverse: what is ported and what changed"). This file is licensed under CC BY-SA 4.0
# (https://creativecommons.org/licenses/by-sa/4.0/); see LICENSE-THIRD-PARTY.
"""TS-Inverse against one recording: python -m attacks.ts_inverse --recording PATH [PATH ...] --out attack_outputs

Levels 1-2: the server sees one update per house (level 2: the gradient-space row g_hat converted back
from LocalDpMod). Each house's update is inverted into its 4 windows by optimising 4 fake windows so
that their update matches it:

    level 1:  local_update(fake)            vs  server_view[h]
    level 2:  clip(local_update(fake), C)   vs  server_view[h]

Level 3: server_view is the MEAN of the n protected updates (view_is_sum False; the sum is
server_view * n). 4n fake windows, 4 per fake house, are optimised so that

    mean_h clip(local_update(fake_h), C)    vs  server_view

which keeps the gradient term on the paper's single-gradient scale. The update is computed with
common.local_update(..., create_graph=True) at the recorded weights, so the matched quantity is
exactly the training gradient.

Loss (their code): sum_params |fake - observed|  +  lambda_P * periodicity(48)  +  lambda_T * trend
+ lambda_Q^obs * bounds(inputs) + lambda_Q^tar * bounds(targets), with the bounds from the quantile
inversion model, trained per recording on attacker-pool gradients at the recorded weights
(attacks/aux_gradients.py). All settings are in config.yaml, attacks.ts_inverse.

Every random draw (fake-window init, restarts, aux samples, inversion-model init and shuffling) is
seeded from the recording's run_seed (common.run_seed(n, nb)) and round, so reruns give identical
output. Resumable: a recording whose outputs exist with the same settings is skipped, and
finished houses / the trained inversion model are reused after an interruption.

Device: --device auto (default) runs the attack on cuda if available, else cpu (aux_gradients.attack_device);
the .json records it. Random draws come from CPU generators (the same on every device); the inversion model
is initialised on CPU and then moved. A finished output is reused on any device; the resume parts in _work/
are tied to the device, so one output's houses and inversion model all come from one device.

Outputs, per recording, in DIR (README, "Attack output format"):
    DIR/<recording stem>__tsinverse.pt     {"rebuilt": tensor}, scaled 0-1: [n, 4, 96] at levels 1-2,
                                           [4n, 96] at level 3 (any order). Scored by eval.score_all.
    DIR/<recording stem>__tsinverse.json   diagnostics only (gradient loss, steps, seeds, the level-3
                                           server_view * n check, inversion-model log). No scores.
    DIR/_work/<recording stem>/            resume parts (per house / level 3, the inversion model)
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import zlib
from pathlib import Path

import torch
import torch.nn as nn

import common
from attacks import aux_gradients
from attacks.recording import load_recording

VERSION = "ts_inverse-3"   # 3: aux samples carry the level's noise (aux_gradients.VERSION aux-2)
ATTACK = "tsinverse"      # the attack name in the output file name (eval.score_all)
L_IN, L_OUT = common.INPUT_LEN, common.OUTPUT_LEN


# --------------------------------------------------------------------------- settings and seeds

def load_settings(overrides: dict | None = None) -> dict:
    """config.yaml attacks.ts_inverse, with overrides merged in (nested dicts merge key by key)."""
    s = copy.deepcopy(common.load_config()["attacks"]["ts_inverse"])
    for k, v in (overrides or {}).items():
        if isinstance(v, dict) and isinstance(s.get(k), dict):
            s[k].update(v)
        else:
            s[k] = v
    return s


def num_steps(settings: dict, windows: int) -> int:
    """Their num_attack_steps = base_num_attack_steps * batch_size * _attack_step_multiplier. An
    explicit settings['steps'] (tests) wins."""
    if settings.get("steps") is not None:
        return int(settings["steps"])
    return int(settings["base_steps"]) * windows * int(settings["step_multiplier"])


def attack_seed(run_seed: int, rnd: int, house: int, restart: int, tag: str) -> int:
    """Seed for one random draw, from (run_seed, round, house index, restart, what it is for).
    house -1 means the whole recording (aux samples, inversion model)."""
    return zlib.crc32(f"ts_inverse|{run_seed}|{rnd}|{house}|{restart}|{tag}".encode())


# --------------------------------------------------------------------------- regularisers (ported)

def periodicity(seq: torch.Tensor, period: int) -> torch.Tensor:
    """Their periodicity_regularization, 'l1_mean': mean |S_t - S_{t+period}|. seq [K, 96]."""
    return (seq[:, :-period] - seq[:, period:]).abs().mean()


def trend_l1(seq: torch.Tensor) -> torch.Tensor:
    """Their trend_consistency_regularization, 'l1_mean': mean |S - trend(S)|, the least-squares line
    per sequence. As in their get_sequence_trend, the trend is computed without gradient."""
    with torch.no_grad():
        t = torch.arange(seq.shape[1], dtype=seq.dtype, device=seq.device).view(1, -1)
        tc = t - t.mean()
        mean = seq.mean(dim=1, keepdim=True)
        beta = (tc * (seq - mean)).sum(dim=1, keepdim=True) / (tc ** 2).sum()
        trend = beta * tc + mean
    return (seq - trend).abs().mean()


def bounds(seq: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Quantile-bounds loss (paper Eq. 11; their out_of_bound_loss). seq [K, L]; q [L, Q] quantile
    predictions in increasing quantile order, the same for every sequence. For each pair
    (q_j, q_{Q-1-j}), j < Q/2: mean relu(S - upper) + mean relu(lower - S); the sum is halved, as in
    their code. Their code pairs the quantiles the other way round (upper = q_j), which adds only the
    band width, a constant, when the predicted quantiles are ordered; this is the paper's form."""
    loss = seq.new_zeros(())
    Q = q.shape[-1]
    for j in range(Q // 2):
        lower, upper = q[:, j].unsqueeze(0), q[:, Q - 1 - j].unsqueeze(0)
        loss = loss + torch.relu(seq - upper).mean() + torch.relu(lower - seq).mean()
    return loss / 2


# --------------------------------------------------------------------------- inversion model (ported)

class ResidualBlock(nn.Module):
    """Their ResidualBlock: FC -> BN -> ReLU -> dropout -> FC -> BN, plus a projected skip, ReLU."""

    def __init__(self, in_features: int, out_features: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(in_features, out_features)
        self.bn1 = nn.BatchNorm1d(out_features)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(out_features, out_features)
        self.bn2 = nn.BatchNorm1d(out_features)
        self.adapt = nn.Sequential()
        if in_features != out_features:
            self.adapt = nn.Sequential(nn.Linear(in_features, out_features), nn.BatchNorm1d(out_features))

    def forward(self, x):
        out = self.dropout(torch.relu(self.bn1(self.fc1(x))))
        out = self.bn2(self.fc2(out))
        return torch.relu(out + self.adapt(x))


class InversionModel(nn.Module):
    """Their ImprovedGradToInputNN_Quantile: gradient [P] -> quantiles of one window's input [48, Q]
    and target [48, Q], one branch each (inversion_batch_size 1: the same quantiles serve every
    window of the batch)."""

    def __init__(self, P: int, hidden: list[int], dropout: float, quantiles: list[float]):
        super().__init__()
        self.quantiles = list(quantiles)
        Q = len(self.quantiles)

        def branch():
            sizes = [P] + list(hidden)
            return nn.Sequential(*[ResidualBlock(sizes[i], sizes[i + 1], dropout) for i in range(len(hidden))])

        self.blocks_input, self.blocks_target = branch(), branch()
        self.fc_input = nn.Linear(hidden[-1], L_IN * Q)
        self.fc_target = nn.Linear(hidden[-1], L_OUT * Q)

    def forward(self, g: torch.Tensor):
        Q = len(self.quantiles)
        qi = self.fc_input(self.blocks_input(g)).view(g.shape[0], L_IN, Q)
        qt = self.fc_target(self.blocks_target(g)).view(g.shape[0], L_OUT, Q)
        return qi, qt


def pinball(pred: torch.Tensor, windows: torch.Tensor, quantiles: list[float]) -> torch.Tensor:
    """Their pinball_loss over a batch: pred [S, 96, Q] (one prediction per sample, shared by its
    windows), windows [S, B, 96]. Mean over all of max((tau-1)e, tau*e), e = window - pred."""
    tau = torch.tensor(quantiles, dtype=pred.dtype, device=pred.device)
    e = windows.unsqueeze(-1) - pred.unsqueeze(1)
    return torch.maximum((tau - 1) * e, tau * e).mean()


def train_inversion_model(grads: torch.Tensor, windows: torch.Tensor, settings: dict, seed: int,
                          device: str | torch.device = "cpu") -> tuple[InversionModel, dict]:
    """Train the inversion model on aux samples (grads [S, P], windows [S, B, 96]): AdamW, pinball loss
    on inputs and targets together, ReduceLROnPlateau on the held-out loss, epochs + 1 passes as in
    their loop. The model is initialised on CPU (the same weights on every device) and trained on
    `device`. Returns the model (eval mode, on `device`) and a short training log."""
    cfg = settings["inversion_model"]
    S = grads.shape[0]
    n_val = max(1, int(round(S * float(cfg["val_fraction"])))) if S > 2 else 0
    tr, va = slice(0, S - n_val), slice(S - n_val, S)
    epochs, bs = int(cfg["epochs"]), int(cfg["batch_size"])
    with torch.random.fork_rng(devices=aux_gradients.rng_devices(device)):   # init and dropout: global RNG
        torch.manual_seed(seed)
        model = InversionModel(grads.shape[1], cfg["hidden"], float(cfg["dropout"]), cfg["quantiles"]).to(device)
        grads, windows = grads.to(device), windows.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]))
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=float(cfg["lr_decay_factor"]),
            patience=max(1, epochs // int(cfg["lr_patience_divisor"])))
        shuffle = torch.Generator().manual_seed(seed + 1)
        g_tr, w_tr = grads[tr], windows[tr]
        log = []
        for epoch in range(epochs + 1):
            model.train()
            order = torch.randperm(g_tr.shape[0], generator=shuffle)
            losses = []
            for i in range(0, len(order), bs):
                idx = order[i:i + bs]
                if len(idx) < 2:                     # BatchNorm needs 2+ samples in training
                    continue
                qi, qt = model(g_tr[idx])
                loss = pinball(torch.cat([qi, qt], 1), w_tr[idx], model.quantiles)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            val = _eval_pinball(model, grads[va], windows[va]) if n_val else (sum(losses) / max(1, len(losses)))
            sched.step(val)
            log.append({"epoch": epoch, "train": sum(losses) / max(1, len(losses)), "val": val})
    model.eval()
    return model, {"epochs": epochs, "samples": S, "val_samples": n_val, "final_val_loss": log[-1]["val"]}


@torch.no_grad()
def _eval_pinball(model: InversionModel, grads: torch.Tensor, windows: torch.Tensor) -> float:
    model.eval()
    qi, qt = model(grads)
    return float(pinball(torch.cat([qi, qt], 1), windows, model.quantiles))


@torch.no_grad()
def predict_quantiles(model: InversionModel, view: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantile predictions for one observed view [P]: (inputs [48, Q], targets [48, Q]), on CPU."""
    model.eval()
    qi, qt = model(view.to(next(model.parameters()).device).unsqueeze(0))
    return qi[0].cpu(), qt[0].cpu()


# --------------------------------------------------------------------------- the attack (ported loop)

def fake_view(model: nn.Module, windows: torch.Tensor, level: int, C: float | None, lr: float) -> torch.Tensor:
    """The view the fake windows [H, W, 96] would produce: level 1-2 (H = 1) the house's update,
    clipped at level 2; level 3 the mean over the H fake houses of clip(local_update, C)."""
    views = torch.stack([aux_gradients.house_view(model, windows[h], level, C, lr, create_graph=True)
                         for h in range(windows.shape[0])])
    return views.mean(0) if level == 3 else views[0]


def grad_match_loss(model, windows, target, level, C, lr) -> torch.Tensor:
    """Their 'l1' gradient loss: sum over parameters of |fake - observed| (= the flat L1 distance)."""
    return (fake_view(model, windows, level, C, lr) - target).abs().sum()


def regulariser(xin: torch.Tensor, xtar: torch.Tensor, settings: dict, q: tuple | None) -> torch.Tensor:
    seq = torch.cat([xin, xtar], 1)
    r = xin.new_zeros(())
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


def invert(model: nn.Module, target: torch.Tensor, level: int, C: float | None, lr: float, houses: int,
           windows_per_house: int, settings: dict, seed: int, quantiles: tuple | None = None,
           device: str | torch.device = "cpu", on_step=None) -> dict:
    """Optimise houses * windows_per_house fake windows against the observed view `target` [P].

    Their loop: init U(0, 1); Adam on (inputs, targets); total = L1 gradient distance + regularisers;
    the input gradient is replaced by its sign; after each step the windows are clamped to [0, 1] on
    every clamp_every-th step; ReduceLROnPlateau steps on the total. steps + 1 iterations, as in their
    range(0, num_attack_steps + 1). restarts > 1 keeps the restart with the lowest gradient loss.
    Runs on `device` (a copy of the model); the init is drawn on CPU, so it is the same on every device.
    The returned recon is on CPU. This is the sequential path (one inversion at a time); the batched path,
    attacks/ts_inverse_batch.py, runs the same loop for many inversions at once.

    on_step (tests only): called after every step as on_step(restart, step, grad_loss, total, input_grad,
    target_grad, inputs, targets), the gradients before the sign, the windows after the update and clamp.
    """
    model = copy.deepcopy(model).to(device)
    target = target.to(device)
    if quantiles is not None:
        quantiles = tuple(q.to(device) for q in quantiles)
    K = houses * windows_per_house
    steps = num_steps(settings, K)
    log_every = max(1, steps // 200)
    best = None
    for restart in range(int(settings["restarts"])):
        g = torch.Generator().manual_seed(int(seed) + restart)
        xin = torch.rand(K, L_IN, generator=g).to(device).requires_grad_(True)
        xtar = torch.rand(K, L_OUT, generator=g).to(device).requires_grad_(True)
        opt = torch.optim.Adam([xin, xtar], lr=float(settings["lr"]))
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=float(settings["lr_decay_factor"]),
            patience=max(1, steps // int(settings["lr_patience_divisor"])))
        trace = []
        for step in range(steps + 1):
            w = torch.cat([xin, xtar], 1).view(houses, windows_per_house, -1)
            gl = grad_match_loss(model, w, target, level, C, lr)
            total = gl + regulariser(xin, xtar, settings, quantiles)
            gin, gtar = torch.autograd.grad(total, [xin, xtar])
            gin_raw = gin
            if settings["sign_input_grads"]:
                gin = gin.sign()
            opt.zero_grad()
            xin.grad, xtar.grad = gin, gtar
            opt.step()
            if step % int(settings["clamp_every"]) == 0:
                with torch.no_grad():
                    xin.clamp_(0, 1)
                    xtar.clamp_(0, 1)
            if on_step is not None:
                on_step(restart, step, gl.detach(), total.detach(), gin_raw, gtar, xin.detach(), xtar.detach())
            sched.step(total.item())
            if step % log_every == 0 or step == steps:
                trace.append([step, gl.item(), total.item()])
        recon = torch.cat([xin, xtar], 1).detach().view(houses, windows_per_house, -1)
        final = float(grad_match_loss(model, recon, target, level, C, lr).detach())
        if best is None or final < best["grad_loss"]:
            best = {"recon": recon.cpu(), "grad_loss": final, "trace": trace, "restart": restart, "steps": steps}
    return best


# --------------------------------------------------------------------------- recordings

def level3_views(rec: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """(mean view, sum view) of a level-3 recording. Flower's SecAgg+ aggregate is the mean
    (view_is_sum False): the sum is server_view * n. A recording with view_is_sum True holds the sum."""
    sv, n = rec["server_view"], rec["n"]
    return (sv / n, sv) if rec["view_is_sum"] else (sv, sv * n)


def _model(rec: dict) -> nn.Module:
    m = common.Model()
    m.load_state_dict(rec["global_model"])
    return m


def fingerprint(settings: dict, use_inversion: bool) -> dict:
    return {"version": VERSION, "inversion_model": bool(use_inversion), "settings": settings}


def _load_part(path: Path, fp: dict):
    if not path.exists():
        return None
    try:
        part = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return None
    return part if json.loads(part.get("fingerprint", "null")) == fp else None


def _save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def output_paths(recording: str | Path, out: str | Path) -> tuple[Path, Path, Path]:
    """(rebuilt .pt, diagnostics .json, resume directory) for one recording."""
    stem, out = Path(recording).stem, Path(out)
    return out / f"{stem}__{ATTACK}.pt", out / f"{stem}__{ATTACK}.json", out / "_work" / stem


def completed(recording: str | Path, out: str | Path, settings: dict, use_inversion: bool = True) -> dict | None:
    """The diagnostics of a finished attack on `recording` in `out` made with these settings, else None."""
    ppath, dpath, _ = output_paths(recording, out)
    if not (dpath.exists() and ppath.exists()):
        return None
    fp = json.loads(json.dumps(fingerprint(settings, use_inversion), sort_keys=True))
    try:
        done = json.loads(dpath.read_text())
    except (ValueError, OSError):
        return None
    return done if done.get("fingerprint") == fp else None


def _load_inversion_model(rec: dict, settings: dict, state: dict, dev) -> InversionModel:
    cfg = settings["inversion_model"]
    inv = InversionModel(common.num_params(_model(rec)), cfg["hidden"], float(cfg["dropout"]), cfg["quantiles"])
    inv.load_state_dict(state)
    return inv.to(dev).eval()


def prepare(path: str | Path, out: str | Path, settings: dict, use_inversion: bool = True,
            aux_cache: str | Path | None = None, device: str | torch.device | None = "auto",
            inversion: str = "train", poll_s: float = 5.0, timeout_s: float | None = None,
            stop_file: str | Path | None = None) -> dict:
    """Everything one recording's attack needs, shared by the sequential path (attack_recording) and the batched
    one (attacks/ts_inverse_batch.py), so both write the same parts and outputs.

    Returns a context dict. ctx["done"] is the finished diagnostics if the recording's outputs already exist with
    these settings (nothing else is filled in). Otherwise: the inversion model is trained (or its part reused), the
    quantile predictions of every inversion are made, and ctx["jobs"] lists the inversions (one per house at
    levels 1-2, one at level 3) with ctx["parts"] holding the finished ones.

    inversion: "train" trains the inversion model if its part is missing; "wait" waits (polling every poll_s, up to
    timeout_s) for the part another process writes (attacks.pipeline --workers: one process trains the inversion
    models while the others attack); once stop_file exists (that process has exited) it stops waiting and raises."""
    path = Path(path)
    dev = aux_gradients.attack_device(device) if not isinstance(device, torch.device) else device
    dname = aux_gradients.device_name(dev)
    done = completed(path, out, settings, use_inversion)
    ctx = {"path": path, "out": Path(out), "settings": settings, "use_inversion": use_inversion, "done": done}
    if done is not None:
        print(f"[{path.stem}] complete in {out}, skipping", flush=True)
        return ctx
    aux_cache = Path(out) / "_aux_cache" if aux_cache is None else Path(aux_cache)
    rec = load_recording(path)
    ppath, dpath, d = output_paths(path, out)
    d.mkdir(parents=True, exist_ok=True)
    fp = fingerprint(settings, use_inversion)
    # Resume parts are tied to the device (unlike a finished output, see completed()).
    fp_json = json.dumps({**fp, "device": dname}, sort_keys=True)

    level, n, rnd, C, lr = rec["level"], rec["n"], rec["round"], rec["C"], rec["lr"]
    W = rec["true_windows"].shape[1]
    rs = common.run_seed(n, rec["nb"])
    model = _model(rec)
    seeds = {"run_seed": rs, "round": rnd}

    # Inversion model: one per recording (all houses share the recorded weights).
    inv, inv_log = None, None
    if use_inversion:
        ip = d / "inversion_model.pt"
        part = _load_part(ip, json.loads(fp_json))
        S = int(settings["aux_samples"])
        seeds["aux"] = aux_gradients.aux_seed(rs, rnd)
        seeds["inversion_model"] = attack_seed(rs, rnd, -1, 0, "inversion_model")
        if part is None and inversion == "wait":
            print(f"[{path.stem}] waiting for the inversion model ({ip})", flush=True)
            t0 = time.monotonic()
            while part is None:
                if timeout_s is not None and time.monotonic() - t0 > timeout_s:
                    raise TimeoutError(f"{ip} did not appear within {timeout_s:g}s")
                stopped = stop_file is not None and Path(stop_file).exists()
                if not stopped:
                    time.sleep(poll_s)
                part = _load_part(ip, json.loads(fp_json))
                if part is None and stopped:
                    raise RuntimeError(f"{ip} was not written: the inversion-model trainer has exited")
        if part is None:
            print(f"[{path.stem}] aux samples ({S}) and inversion model", flush=True)
            t0 = time.perf_counter()
            grads, wins, _dates, aux_info = aux_gradients.cached_aux_samples(rec, path, S, aux_cache, dev)
            print(f"[{path.stem}] aux set {'loaded from' if aux_info['from_cache'] else 'saved to'} "
                  f"{aux_info['path']}", flush=True)
            inv, inv_log = train_inversion_model(grads, wins, settings, seeds["inversion_model"], dev)
            del grads, wins
            state = {k: v.cpu() for k, v in inv.state_dict().items()}
            _save({"fingerprint": fp_json, "state": state, "log": json.dumps(inv_log),
                   "wall_s": time.perf_counter() - t0}, ip)
        else:
            inv = _load_inversion_model(rec, settings, part["state"], dev)
            inv_log = json.loads(part["log"])

    jobs, parts = [], {}
    if level in (1, 2):
        for h in range(n):
            jobs.append({"key": h, "house": h, "part_path": d / f"house_{h}.pt", "target": rec["server_view"][h],
                         "level": level, "C": None if level == 1 else C, "houses": 1,
                         "init_seed": attack_seed(rs, rnd, h, 0, "init")})
    else:
        mean_view, _ = level3_views(rec)
        jobs.append({"key": "level3", "house": None, "part_path": d / "level3.pt", "target": mean_view, "level": 3,
                     "C": C, "houses": n, "init_seed": attack_seed(rs, rnd, -1, 0, "init")})
    for j in jobs:
        part = _load_part(j["part_path"], json.loads(fp_json))
        if part is not None:
            parts[j["key"]] = part
        j["quantiles"] = predict_quantiles(inv, j["target"]) if inv is not None and part is None else None
    del inv
    ctx.update(rec=rec, model=model, level=level, n=n, W=W, lr=lr, fp=fp, fp_json=fp_json, dname=dname,
               ppath=ppath, dpath=dpath, seeds=seeds, inv_log=inv_log, jobs=jobs, parts=parts, device=dev)
    return ctx


def pending(ctx: dict) -> list[dict]:
    """The context's inversions that still have no part."""
    return [] if ctx["done"] is not None else [j for j in ctx["jobs"] if j["key"] not in ctx["parts"]]


def save_part(ctx: dict, job: dict, res: dict, wall_s: float, mode: str = "sequential", batch: int = 1) -> dict:
    """Write one inversion's part (house_{h}.pt or level3.pt) from invert()'s (or the batched path's) result.
    wall_s: wall seconds of the optimisation that produced it; with mode "batched", of the whole batch of `batch`
    inversions run together."""
    recon = res["recon"][0] if job["house"] is not None else res["recon"].reshape(ctx["n"] * ctx["W"], -1)
    part = {"fingerprint": ctx["fp_json"], "recon": recon, "grad_loss": res["grad_loss"],
            "trace": json.dumps(res["trace"]), "steps": res["steps"], "restart": res["restart"],
            "init_seed": job["init_seed"], "wall_s": float(wall_s), "mode": mode, "batch": int(batch)}
    _save(part, job["part_path"])
    ctx["parts"][job["key"]] = part
    name = f"house {job['house'] + 1}/{ctx['n']}" if job["house"] is not None else "level 3"
    print(f"[{ctx['path'].stem}] {name}: grad loss {res['grad_loss']:.4g}", flush=True)
    return part


def _summary(house, part):
    trace = json.loads(part["trace"])
    return {"house": house, "grad_loss_start": trace[0][1] if trace else None,
            "grad_loss_final": float(part["grad_loss"]), "steps": int(part["steps"]),
            "restart": int(part["restart"]), "init_seed": int(part["init_seed"]),
            "wall_s": part.get("wall_s"), "mode": part.get("mode"), "batch": part.get("batch")}


def finish(ctx: dict) -> dict:
    """Write the recording's outputs (.pt and .json diagnostics) from its parts; returns the diagnostics."""
    if ctx["done"] is not None:
        return ctx["done"]
    missing = pending(ctx)
    if missing:
        raise RuntimeError(f"{ctx['path'].name}: {len(missing)} inversions have no part yet")
    rec, level, n, W, path = ctx["rec"], ctx["level"], ctx["n"], ctx["W"], ctx["path"]
    model, C, lr = ctx["model"], rec["C"], ctx["lr"]
    if level in (1, 2):
        rebuilt = torch.empty(n, W, rec["true_windows"].shape[2])
        for h in range(n):
            rebuilt[h] = ctx["parts"][h]["recon"]
        attacks = [_summary(h, ctx["parts"][h]) for h in range(n)]
    else:
        rebuilt = ctx["parts"]["level3"]["recon"]
        attacks = [_summary(None, ctx["parts"]["level3"])]

    diagnostics = {
        "recording": path.name, "attack": ATTACK, "level": level, "eps": rec["eps"], "n": n, "nb": rec["nb"],
        "round": rec["round"], "rebuilt_shape": list(rebuilt.shape), "seeds": ctx["seeds"], "device": ctx["dname"],
        "fingerprint": json.loads(json.dumps(ctx["fp"], sort_keys=True)),
        "inversion_model": ctx["inv_log"],
        "inversions": attacks,
    }
    if level == 3:
        _, sum_view = level3_views(rec)
        fake_sum = fake_view(model, rebuilt.view(n, W, -1), 3, C, lr).detach() * n
        true_sum = fake_view(model, rec["true_windows"], 3, C, lr).detach() * n
        diagnostics["server_view_times_n_check"] = {   # L1 distances to server_view * n
            "view_is_sum": rec["view_is_sum"],
            "server_view_times_n_l1_norm": float(sum_view.abs().sum()),
            "rebuilt_l1": float((fake_sum - sum_view).abs().sum()),
            "true_windows_l1": float((true_sum - sum_view).abs().sum()),   # noise + quantisation only
        }
    ppath, dpath = ctx["ppath"], ctx["dpath"]
    _save({"rebuilt": rebuilt.contiguous()}, ppath)
    tmp = dpath.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(diagnostics, indent=1))
    tmp.replace(dpath)
    worst = max(a["grad_loss_final"] for a in attacks)
    print(f"[{path.stem}] wrote {ppath.name} {tuple(rebuilt.shape)}, max final grad loss {worst:.4g}", flush=True)
    return diagnostics


def attack_recording(path: str | Path, out: str | Path, settings: dict, use_inversion: bool = True,
                     aux_cache: str | Path | None = None, device: str | None = "auto") -> dict:
    """Attack one recording, one inversion at a time (the sequential path); write DIR/<stem>__tsinverse.pt
    ({"rebuilt"}) and DIR/<stem>__tsinverse.json (diagnostics). Skips a recording whose outputs already exist
    with the same settings. The aux set comes from aux_gradients.cached_aux_samples (shared with the learned
    inverter through aux_cache, default DIR/_aux_cache). device: "auto" (cuda if available), "cpu" or "cuda".
    Returns the diagnostics. The batched path is attacks.ts_inverse_batch.attack_recordings."""
    ctx = prepare(path, out, settings, use_inversion, aux_cache, device)
    for job in pending(ctx):
        t0 = time.perf_counter()
        res = invert(ctx["model"], job["target"], job["level"], job["C"], ctx["lr"], job["houses"], ctx["W"],
                     settings, job["init_seed"], job["quantiles"], ctx["device"])
        save_part(ctx, job, res, time.perf_counter() - t0)
    return finish(ctx)

def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m attacks.ts_inverse", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recording", nargs="+", required=True, help="recording file(s)")
    p.add_argument("--out", default="attack_outputs",
                   help="attack output directory (eval.score_all --attacks), default attack_outputs")
    p.add_argument("--aux-cache", default=None,
                   help="aux-set cache directory, shared with attacks.learned_inverter (default OUT/_aux_cache)")
    p.add_argument("--device", default="auto", choices=list(aux_gradients.DEVICES),
                   help="auto (default): cuda if available, else cpu")
    p.add_argument("--batched", action="store_true",
                   help="batched path (attacks/ts_inverse_batch.py): a recording's houses at once at levels 1-2, "
                        "level-3 recordings with the same n together; the same parts and outputs")
    p.add_argument("--cuda-graphs", action="store_true", help="with --batched on cuda: replay each step as a CUDA graph")
    p.add_argument("--max-batch", type=int, default=0, help="with --batched: at most this many inversions per batch "
                                                             "(0, default: no limit)")
    p.add_argument("--wait-inversion", action="store_true",
                   help="wait for each recording's inversion-model part instead of training it (attacks.pipeline "
                        "--workers: another process trains them)")
    p.add_argument("--wait-until", default=None, help=argparse.SUPPRESS)   # with --wait-inversion: stop file
    p.add_argument("--poll", type=float, default=5.0, help=argparse.SUPPRESS)  # with --wait-inversion: seconds
    p.add_argument("--no-inversion-model", action="store_true",
                   help="TESTS ONLY: skip the inversion model and its bounds term (not a grid option)")
    p.add_argument("--steps", type=int, default=None, help=argparse.SUPPRESS)          # tests only
    p.add_argument("--aux-samples", type=int, default=None, help=argparse.SUPPRESS)    # tests only
    p.add_argument("--epochs", type=int, default=None, help=argparse.SUPPRESS)         # tests only
    a = p.parse_args(argv)
    over = {}
    if a.steps is not None:
        over["steps"] = a.steps
    if a.aux_samples is not None:
        over["aux_samples"] = a.aux_samples
    if a.epochs is not None:
        over["inversion_model"] = {"epochs": a.epochs}
    settings = load_settings(over)
    use_inv = bool(settings["inversion_model"]["enabled"]) and not a.no_inversion_model
    if a.batched:
        from attacks import ts_inverse_batch
        res = ts_inverse_batch.attack_recordings(a.recording, a.out, settings, use_inv, a.aux_cache, a.device,
                                                 inversion="wait" if a.wait_inversion else "train",
                                                 cuda_graph=a.cuda_graphs, max_batch=a.max_batch, poll_s=a.poll,
                                                 stop_file=a.wait_until)
        return 1 if any(r is None for r in res) else 0
    if a.cuda_graphs or a.max_batch or a.wait_inversion:
        p.error("--cuda-graphs, --max-batch and --wait-inversion need --batched")
    for r in a.recording:
        attack_recording(r, a.out, settings, use_inv, a.aux_cache, a.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
