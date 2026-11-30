"""Tier A extras of the full grid (scoring only): python -m eval.grid extras --root ROOT

Everything here is EXTRA: it is written to ROOT/grid/results_extra (and its own LaTeX file, extra.tex), never to
ROOT/grid/results, and it never changes the core results. It reads the recordings, the attack outputs, the core
per_house.csv and the training logs.

  1. Attacker-feasible scoring (feasible_*.csv). The core scores pair the rebuilt windows with the TRUE windows
     (Hungarian; at level 3 also assigning windows to houses): an upper bound. Here the attacker pairs each rebuilt
     window with a date using only what it knows, the same-date blind guess of each of the round's dates (Hungarian on
     sMAPE against the guesses). Levels 1-2: each house's 4 windows are paired with the 4 dates (the server knows
     which row is which house). Level 3: the 4n windows are paired with the 4 dates (n slots each) and NOT assigned to
     houses: a house's score on a date is the expected sMAPE of a house assignment made at random, i.e. the mean over
     that date's n windows. Shown next to the best-case (core) score and the blind guess.
  2. Noise audit (noise_audit.csv). Round-1 recordings, level 3 eps = 1 minus eps = none and level 2 eps = 1 minus
     eps = 8, at the same (n, k). First it checks that the two recordings have identical round-1 model, houses and
     dates, and stops (NoiseAuditMismatch) if not. Then the measured spread (std over coordinates of the difference
     of the server views) against the prediction:
       level 3: the noise in the mean of n shares N(0, sigma^2/n) is sigma/n per coordinate; plus SecAgg+'s
                stochastic rounding (step d = 2 clipping_range / quantization_range, variance about d^2/6 per house
                value, so d^2/(6n) in each mean and d^2/(3n) in the difference): sqrt((sigma/n)^2 + d^2/(3n)).
       level 2: LocalDpMod draws N(0, std^2) from numpy's global generator, which the client seeds from
                (run_seed, round, partition id), the same in both runs: the two noises are sigma_1 z and sigma_8 z with
                the SAME z, so the difference has std |sigma_1 - sigma_8| (if the draws were independent it would be
                sqrt(sigma_1^2 + sigma_8^2); both are listed), plus float32 rounding of the returned weights.
  3. Per-house exposure vs distinctiveness (exposure_distinctiveness.csv: Figure 2's per-house data plus
     distinctiveness, the RMSE in kWh between the house's true windows and the mean of the other n-1 houses' windows;
     fig_extra_exposure_vs_distinctiveness.png), with Spearman rho per setting.
  4. Cost versus protection (cost_vs_protection.csv, fig_extra_cost_vs_protection.png): forecast test MAE (mean over
     k) against the attack's gain over the blind guess (best-case sMAPE, blind - attack, all houses, k and rounds), one
     dot per (level, eps, n).
  5. Trend over n at level 3 (trend_level3.csv): per attack and eps, the OLS slope of the gain over blind against n,
     one point per neighbourhood run (n, k; the gain averaged over its houses and rounds), with its standard error.
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from scipy.stats import t as student_t  # noqa: E402

import common  # noqa: E402
import data  # noqa: E402
import drive_io  # noqa: E402
from attacks.recording import load_recording  # noqa: E402
from eval import exposure as E  # noqa: E402
from eval import figures as F  # noqa: E402
from eval import forecast_table  # noqa: E402
from eval import grid  # noqa: E402
from eval import metrics as M  # noqa: E402
from eval.baseline import blind_guess  # noqa: E402
from eval.score_all import load_attack_output  # noqa: E402

LABEL = "Tier A extra (not part of the core results)"
KEYS = ["attack", "level", "eps", "n", "nb", "round", "house"]


class NoiseAuditMismatch(RuntimeError):
    """Two recordings that should share the round-1 model, houses and dates do not."""


# --------------------------------------------------------------------------- 1. attacker-feasible scoring

def _np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def feasible_one(rec: dict, rebuilt, attack: str, mode: str = "same_date") -> list[dict]:
    """Per-house rows {keys, smape_feasible, smape_blind}: pairing by the same-date guess only (module docstring)."""
    level, n = int(rec["level"]), int(rec["n"])
    true = data.unscale(_np(rec["true_windows"]).astype(float))                 # [n, W, 96] kWh
    W = true.shape[1]
    prior = data.unscale(blind_guess(rec["dates"], mode).astype(float))          # [W, 96]
    rb = data.unscale(_np(rebuilt).astype(float))
    eps = float(rec.get("eps", 0) or 0)
    rows = []
    if level in (1, 2):
        rb = rb.reshape(n, W, -1)
        for h in range(n):
            r, c = linear_sum_assignment(M.smape(rb[h][:, None, :], prior[None, :, :]))
            by_date = np.empty_like(rb[h])
            by_date[c] = rb[h][r]
            s_f = [M.smape(by_date[d], true[h, d]) for d in range(W)]
            s_b = [M.smape(prior[d], true[h, d]) for d in range(W)]
            rows.append(dict(attack=attack, level=level, eps=eps, n=n, nb=int(rec["nb"]), round=int(rec["round"]),
                             house=rec["house_ids"][h], smape_feasible=float(np.mean(s_f)),
                             smape_blind=float(np.mean(s_b))))
        return rows
    rb = rb.reshape(n * W, -1)
    slots = np.tile(prior, (n, 1))                                               # slot j is date j % W
    r, c = linear_sum_assignment(M.smape(rb[:, None, :], slots[None, :, :]))
    date_of = np.empty(n * W, dtype=int)
    date_of[r] = c % W
    for h in range(n):
        s_f = [float(np.mean([M.smape(w, true[h, d]) for w in rb[date_of == d]])) for d in range(W)]
        s_b = [M.smape(prior[d], true[h, d]) for d in range(W)]
        rows.append(dict(attack=attack, level=level, eps=eps, n=n, nb=int(rec["nb"]), round=int(rec["round"]),
                         house=rec["house_ids"][h], smape_feasible=float(np.mean(s_f)),
                         smape_blind=float(np.mean(s_b))))
    return rows


def feasible(recordings: list[Path], attack_outputs: Path, per_house: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-house rows with smape_feasible, smape_best (core) and smape_blind; per-setting summary)."""
    rows = []
    for p in recordings:
        rec = load_recording(p)
        for a in grid.ATTACK_NAMES:
            rows += feasible_one(rec, load_attack_output(Path(attack_outputs) / f"{p.stem}__{a}.pt"), a)
    df = pd.DataFrame(rows)
    core = per_house[KEYS + ["smape_attack", "smape_blind"]].rename(
        columns={"smape_attack": "smape_best", "smape_blind": "smape_blind_core"})
    df = df.merge(core, on=KEYS, how="left", validate="one_to_one")
    if df["smape_best"].isna().any():
        raise RuntimeError("per_house.csv does not cover every recording: run the score step again")
    if not np.allclose(df["smape_blind"], df["smape_blind_core"], atol=1e-6):
        raise RuntimeError("the blind guess differs from the core scores' (per_house.csv)")
    df = df.drop(columns="smape_blind_core")
    return df, summarise_feasible(df, ["attack", "level", "eps", "n", "round"])


def summarise_feasible(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    out = []
    for key, g in df.groupby(keys):
        f = M.paired_test(g["smape_feasible"], g["smape_blind"])
        b = M.paired_test(g["smape_best"], g["smape_blind"])
        out.append({**dict(zip(keys, key)), "houses": len(g), "smape_best": g["smape_best"].mean(),
                    "smape_feasible": g["smape_feasible"].mean(), "smape_blind": g["smape_blind"].mean(),
                    "improvement_best": b["improvement"], "se_best": b["se"], "holds_best": b["holds"],
                    "improvement_feasible": f["improvement"], "se_feasible": f["se"], "holds_feasible": f["holds"]})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- 2. noise audit

def _same_round1(a: dict, b: dict) -> list[str]:
    bad = []
    if list(a["global_model"]) != list(b["global_model"]) or any(
            not bool((a["global_model"][k] == b["global_model"][k]).all()) for k in a["global_model"]):
        bad.append("round-1 model")
    if list(a["house_ids"]) != list(b["house_ids"]):
        bad.append("houses")
    if list(a["dates"]) != list(b["dates"]):
        bad.append("dates")
    return bad


def noise_pairs(cfg: dict) -> list[tuple[str, str, str]]:
    """(label, recording A, recording B) for every n and k: level 3 eps 1 vs none, level 2 eps 1 vs 8 (round 1)."""
    exp = cfg["experiment"]
    out = []
    for n in exp["n"]:
        for k in exp["neighbourhoods_k"]:
            out.append(("level 3: eps 1 - eps none", f"L3_eps1_n{n}_nb{k}_r1.pt", f"L3_eps0_n{n}_nb{k}_r1.pt"))
            out.append(("level 2: eps 1 - eps 8", f"L2_eps1_n{n}_nb{k}_r1.pt", f"L2_eps8_n{n}_nb{k}_r1.pt"))
    return out


def noise_audit(recordings_dir: Path, cfg: dict) -> pd.DataFrame:
    """The noise audit (module docstring). Raises NoiseAuditMismatch before measuring anything if any pair differs in
    round-1 model, houses or dates."""
    pairs = noise_pairs(cfg)
    loaded, bad = [], []
    for label, na, nb in pairs:
        a, b = load_recording(Path(recordings_dir) / na), load_recording(Path(recordings_dir) / nb)
        diff = _same_round1(a, b)
        if diff:
            bad.append(f"{na} vs {nb}: {', '.join(diff)} differ")
        loaded.append((label, na, nb, a, b))
    if bad:
        raise NoiseAuditMismatch("noise audit stopped: recordings with the same k must share the round-1 model, houses "
                                 "and dates, and these do not:\n  " + "\n  ".join(bad))
    sa = cfg["secaggplus"]
    cr = float(cfg["calibration"]["clipping_range"])
    qr = float(sa.get("quantization_range") or 2 ** 22)
    step = 2 * cr / qr
    rows = []
    for label, na, nb, a, b in loaded:
        n, lr = int(a["n"]), float(a["lr"])
        d = (a["server_view"].double() - b["server_view"].double()).reshape(-1).numpy()
        row = {"comparison": label, "recording_a": na, "recording_b": nb, "n": n, "k": int(a["nb"]), "values": d.size,
               "measured_std": float(d.std(ddof=1)), "measured_mean": float(d.mean())}
        if a["level"] == 3:
            sigma = float(a["sigma"])
            noise, rounding = sigma / n, math.sqrt(step ** 2 / (3 * n))
            row.update(sigma_a=sigma, sigma_b=float(b["sigma"] or 0.0), predicted_noise_std=noise,
                       predicted_rounding_std=rounding, predicted_std=math.hypot(noise, rounding),
                       predicted_std_if_independent=None,
                       note=f"sigma/n per coordinate in the mean + SecAgg+ rounding (step {step:.3g})")
        else:
            s1, s8 = float(a["sigma"]), float(b["sigma"])
            w = np.concatenate([v.reshape(-1).numpy() for v in a["global_model"].values()]).astype(np.float32)
            ulp = float(np.sqrt(np.mean(np.spacing(np.abs(w)).astype(float) ** 2)))
            rounding = math.sqrt(2.0) * ulp / math.sqrt(12.0) / lr       # float32 weights, back to gradient space
            row.update(sigma_a=s1, sigma_b=s8, predicted_noise_std=abs(s1 - s8), predicted_rounding_std=rounding,
                       predicted_std=math.hypot(abs(s1 - s8), rounding),
                       predicted_std_if_independent=math.hypot(math.hypot(s1, s8), rounding),
                       note="same numpy draws in both runs (LocalDpMod, client-seeded): |sigma_1 - sigma_8|")
        row["ratio_measured_to_predicted"] = row["measured_std"] / row["predicted_std"]
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 3. exposure vs distinctiveness

def distinctiveness(rec: dict) -> dict[str, float]:
    """{house id: RMSE (kWh) between its true windows and the mean of the other houses' windows on the same dates}."""
    true = data.unscale(_np(rec["true_windows"]).astype(float))
    n = true.shape[0]
    out = {}
    for h in range(n):
        others = np.delete(true, h, axis=0).mean(0)
        out[rec["house_ids"][h]] = float(np.sqrt(((true[h] - others) ** 2).mean()))
    return out


def exposure_distinctiveness(per_house: pd.DataFrame, recordings_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    g3, _ = E.analyse(per_house)                                 # Figure 2's per-house data (level 3)
    dist = {}
    for (eps, n, nb, rnd) in g3[["eps", "n", "nb", "round"]].drop_duplicates().itertuples(index=False):
        name = f"L3_eps{'0' if eps == 0 else f'{eps:g}'}_n{int(n)}_nb{int(nb)}_r{int(rnd)}.pt"
        for h, v in distinctiveness(load_recording(Path(recordings_dir) / name)).items():
            dist[(float(eps), int(n), int(nb), int(rnd), h)] = v
    g3 = g3.copy()
    g3["distinctiveness_kwh"] = [dist[(float(r.eps), int(r.n), int(r.nb), int(r.round), r.house)]
                                 for r in g3.itertuples()]
    rows = []
    for key, g in g3.groupby(["attack", "eps", "n", "round"]):
        row = dict(zip(["attack", "eps", "n", "round"], key), houses=len(g))
        for col in ("distinctiveness_kwh", "share_of_use", "unusual_kwh"):
            rho, p = spearmanr(g[col], g["success"]) if len(g) > 2 else (float("nan"),) * 2
            row[f"rho_{col}"], row[f"p_{col}"] = rho, p
        rows.append(row)
    return g3, pd.DataFrame(rows)


def plot_distinctiveness(g3: pd.DataFrame, path: str | Path, rnd: int = 1) -> None:
    g = g3[g3["round"] == rnd]
    eps_values = sorted(g["eps"].unique())
    fig, axes = plt.subplots(len(eps_values), 1, figsize=(5.5, 2.9 * len(eps_values)), sharex=True, squeeze=False)
    for row, eps in enumerate(eps_values):
        ax = axes[row][0]
        ge = g[g["eps"] == eps]
        for attack, color, marker in [("inverter", E.BLUE, "o"), ("tsinverse", E.ORANGE, "s")]:
            a = ge[ge["attack"] == attack]
            if len(a):
                ax.scatter(a["distinctiveness_kwh"], a["success"], s=22, color=color, marker=marker, alpha=0.8,
                           edgecolor="white", linewidth=0.8, label=attack)
        ax.axhline(0, color=E.QUIET, linewidth=1, linestyle="--")
        ax.grid(color=E.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        name = "no noise" if eps == 0 else f"ε = {eps:g}"
        ax.set_ylabel(f"{name}\nbetter than blind\n(sMAPE points)", color=E.INK)
    axes[-1][0].set_xlabel("Distinctiveness: RMSE from the other houses' mean (kWh)", color=E.INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(f"{LABEL}\nLevel 3, round {rnd}: exposure vs distinctiveness", x=0.02, ha="left", fontsize=10,
                 color=E.INK)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- 4. cost versus protection

def cost_vs_protection(per_house: pd.DataFrame, logs_dir: Path) -> pd.DataFrame:
    fc = forecast_table.summarise(forecast_table.collect(str(logs_dir)))
    rows = []
    for (attack, level, eps, n), g in per_house.groupby(["attack", "level", "eps", "n"]):
        m, se = M.mean_se(g["smape_blind"] - g["smape_attack"])
        f = fc[(fc["level"] == level) & (fc["eps"] == eps) & (fc["n"] == n)]
        if f.empty:
            raise RuntimeError(f"no forecast row for level {level}, eps {eps}, n {n}")
        rows.append({"attack": attack, "level": int(level), "eps": float(eps), "n": int(n), "houses": len(g),
                     "gain_over_blind": m, "gain_se": se, "forecast_mae_kwh": float(f["mae_kwh"].iloc[0]),
                     "forecast_mae_se": float(f["mae_se"].iloc[0])})
    return pd.DataFrame(rows)


def plot_cost_vs_protection(df: pd.DataFrame, path: str | Path) -> None:
    attacks = [a for a in ("inverter", "tsinverse") if a in set(df["attack"])]
    titles = {"inverter": "Learned inverter", "tsinverse": "TS-Inverse"}
    sizes = {n: 18 + 10 * i for i, n in enumerate(sorted(df["n"].unique()))}
    fig, axes = plt.subplots(1, len(attacks), figsize=(5 * len(attacks), 4), sharey=True, squeeze=False)
    for ax, attack in zip(axes[0], attacks):
        a = df[df["attack"] == attack]
        for (level, eps), label, color, marker in F.SERIES:
            g = a[(a["level"] == level) & (a["eps"] == eps)].sort_values("n")
            if g.empty:
                continue
            ax.errorbar(g["forecast_mae_kwh"], g["gain_over_blind"], yerr=2 * g["gain_se"].fillna(0),
                        xerr=g["forecast_mae_se"].fillna(0), fmt="none", ecolor=color, alpha=0.6, capsize=2)
            ax.scatter(g["forecast_mae_kwh"], g["gain_over_blind"], s=[sizes[n] * 3 for n in g["n"]], color=color,
                       marker=marker, edgecolor="white", linewidth=0.8, label=label, zorder=3)
            for r in g.itertuples():
                ax.annotate(f"n={r.n}", (r.forecast_mae_kwh, r.gain_over_blind), fontsize=6.5, color=E.QUIET,
                            xytext=(4, 3), textcoords="offset points")
        ax.axhline(0, color=E.QUIET, linewidth=1, linestyle="--")
        ax.set_title(titles[attack], loc="left", fontsize=11, color=E.INK)
        ax.set_xlabel("Forecast test MAE (kWh), lower = cheaper", color=E.INK)
        ax.grid(color=E.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0][0].set_ylabel("Attack gain over blind\n(sMAPE points, best case)", color=E.INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle(f"{LABEL}\nCost versus protection: one dot per (level, ε, n); bars = ±2 SE (gain), ±1 SE (MAE)",
                 x=0.02, ha="left", fontsize=10, color=E.INK)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- 5. trend over n at level 3

def ols_slope(x, y) -> dict:
    """OLS slope of y on x with its standard error (m - 2 degrees of freedom), t and the two-sided p."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = len(x)
    xc = x - x.mean()
    sxx = float((xc ** 2).sum())
    if m < 3 or sxx == 0:
        return {"points": m, "slope": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan")}
    slope = float((xc * (y - y.mean())).sum() / sxx)
    resid = y - (y.mean() + slope * xc)
    se = float(math.sqrt((resid ** 2).sum() / (m - 2) / sxx)) if m > 2 else float("nan")
    tv = slope / se if se > 0 else float("nan")
    p = float(2 * student_t.sf(abs(tv), m - 2)) if m > 2 and math.isfinite(tv) else float("nan")
    return {"points": m, "slope": slope, "se": se, "t": tv, "p": p}


def trend_level3(per_house: pd.DataFrame) -> pd.DataFrame:
    g3 = per_house[per_house["level"] == 3].copy()
    g3["gain"] = g3["smape_blind"] - g3["smape_attack"]
    runs = g3.groupby(["attack", "eps", "n", "nb"])["gain"].mean().reset_index()
    rows = []
    for (attack, eps), g in runs.groupby(["attack", "eps"]):
        rows.append({"attack": attack, "eps": float(eps), **ols_slope(g["n"], g["gain"]),
                     "mean_gain": float(g["gain"].mean())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- tables and the whole step

def _eps(e) -> str:
    return "none" if e == 0 else f"{float(e):g}"


def _f(x, fmt=".2f") -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:{fmt}}"


def write_tex(path: Path, fsum: pd.DataFrame, audit: pd.DataFrame, dist: pd.DataFrame, cvp: pd.DataFrame,
              trend: pd.DataFrame) -> None:
    T, pm = grid.latex_tabular, grid._pm_tex
    parts = [f"% {LABEL}: eval/grid_extra.py. Not part of the core results (ROOT/grid/results).", ""]
    parts += ["% 1. Attacker-feasible scoring vs best case (sMAPE %, pooled over the attacked rounds)",
              T(["Attack", "Level", "$\\varepsilon$", "Houses", "Best case", "Feasible", "Blind",
                 "Feasible gain $\\pm$ SE", "Holds (feasible)"],
                [[a.attack, str(a.level), _eps(a.eps), str(a.n), _f(a.smape_best, ".1f"), _f(a.smape_feasible, ".1f"),
                  _f(a.smape_blind, ".1f"), pm(a.improvement_feasible, a.se_feasible), "yes" if a.holds_feasible else "no"]
                 for a in fsum.itertuples()], "lrlrrrrll"), ""]
    parts += ["% 2. Noise audit (round 1): measured std of the view difference vs predicted",
              T(["Comparison", "Houses", "$k$", "Measured std", "Predicted std", "Ratio"],
                [[grid.tex(r.comparison), str(r.n), str(r.k), f"{r.measured_std:.4g}", f"{r.predicted_std:.4g}",
                  f"{r.ratio_measured_to_predicted:.3f}"] for r in audit.itertuples()], "lrrrrr"), ""]
    d1 = dist[dist["round"] == 1]
    parts += ["% 3. Level 3, round 1: Spearman rho of exposure (gain over blind) with distinctiveness",
              T(["Attack", "$\\varepsilon$", "Houses", "$\\rho$ distinctiveness", "$p$", "$\\rho$ share of use",
                 "$\\rho$ distance from blind"],
                [[r.attack, _eps(r.eps), str(r.n), _f(r.rho_distinctiveness_kwh), _f(r.p_distinctiveness_kwh, ".3g"),
                  _f(r.rho_share_of_use), _f(r.rho_unusual_kwh)] for r in d1.itertuples()], "llrrrrr"), ""]
    parts += ["% 4. Cost versus protection: forecast MAE (kWh) and the gain over blind (sMAPE points, best case)",
              T(["Attack", "Level", "$\\varepsilon$", "Houses", "Forecast MAE", "Gain over blind"],
                [[r.attack, str(r.level), _eps(r.eps), str(r.n), pm(r.forecast_mae_kwh, r.forecast_mae_se, ".4f"),
                  pm(r.gain_over_blind, r.gain_se)] for r in cvp.itertuples()], "lrlrll"), ""]
    parts += ["% 5. Level 3: slope of the gain over blind vs n (sMAPE points per house), one point per run",
              T(["Attack", "$\\varepsilon$", "Runs", "Slope $\\pm$ SE", "$t$", "$p$"],
                [[r.attack, _eps(r.eps), str(r.points), pm(r.slope, r.se, ".3g"), _f(r.t), _f(r.p, ".3g")]
                 for r in trend.itertuples()], "llrlrr"), ""]
    path.write_text("\n".join(parts))


def write_md(path: Path, fsum: pd.DataFrame, audit: pd.DataFrame, trend: pd.DataFrame) -> None:
    lines = [f"# {LABEL}", "", "Scoring-only extras (eval/grid_extra.py). The core results are in ../results.", "",
             "## 1. Attacker-feasible scoring (pairing by the same-date guess; level 3: no house assignment)", "",
             "Pooled over the attacked rounds. Best case = the core score (Hungarian on the true data).", "",
             "| Attack | Level | ε | Houses | Best case | Feasible | Blind | Feasible gain ± SE | Protection holds (feasible) |",
             "|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {a.attack} | {a.level} | {_eps(a.eps)} | {a.n} | {a.smape_best:.1f} | {a.smape_feasible:.1f} | "
              f"{a.smape_blind:.1f} | {grid._pm(a.improvement_feasible, a.se_feasible)} | "
              f"{'yes' if a.holds_feasible else 'no'} |" for a in fsum.itertuples()]
    lines += ["", "## 2. Noise audit (round 1)", "",
              "| Comparison | Houses | k | Measured std | Predicted std | Ratio | Note |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r.comparison} | {r.n} | {r.k} | {r.measured_std:.4g} | {r.predicted_std:.4g} | "
              f"{r.ratio_measured_to_predicted:.3f} | {r.note} |" for r in audit.itertuples()]
    lines += ["", "## 5. Level 3: trend of the gain over blind with n", "",
              "| Attack | ε | Runs | Slope ± SE (sMAPE points per house) | t | p |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.attack} | {_eps(r.eps)} | {r.points} | {grid._pm(r.slope, r.se)} | {_f(r.t)} | {_f(r.p, '.3g')} |"
              for r in trend.itertuples()]
    lines += ["", "Figures: fig_extra_exposure_vs_distinctiveness.png (3), fig_extra_cost_vs_protection.png (4)."]
    path.write_text("\n".join(lines) + "\n")


def run(root: str | Path, scratch: str | Path, config_path: str | Path = "config.yaml",
        timeout_s: float = drive_io.VERIFY_TIMEOUT_S, poll_s: float = drive_io.VERIFY_POLL_S) -> list[Path]:
    """All five extras into local scratch, then copied to ROOT/grid/results_extra. The noise audit's identity check
    runs first: a mismatch stops the step before anything is written."""
    L = grid.layout(root)
    drive_io.require_dirs([L["recordings"], L["logs"], L["attack_outputs"], L["results"], L["extra"]])
    cfg = common.load_config(config_path)
    recs = grid.grid_recordings(root, config_path)
    out = grid.results_scratch(scratch) / "extra"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    audit = noise_audit(L["recordings"], cfg)                       # stops here on a mismatch
    per_house = pd.read_csv(grid.fetch_results(root, scratch, ("per_house.csv",)) / "per_house.csv",
                            dtype={"house": str})
    f_rows, f_sum = feasible(recs, L["attack_outputs"], per_house)
    f_pool = summarise_feasible(f_rows, ["attack", "level", "eps", "n"])
    g3, dist = exposure_distinctiveness(per_house, L["recordings"])
    cvp = cost_vs_protection(per_house, L["logs"])
    trend = trend_level3(per_house)

    audit.to_csv(out / "noise_audit.csv", index=False)
    f_rows.to_csv(out / "feasible_per_house.csv", index=False)
    f_sum.to_csv(out / "feasible_summary.csv", index=False)
    f_pool.to_csv(out / "feasible_summary_pooled_rounds.csv", index=False)
    g3.to_csv(out / "exposure_distinctiveness.csv", index=False)
    dist.to_csv(out / "exposure_distinctiveness_spearman.csv", index=False)
    plot_distinctiveness(g3, out / "fig_extra_exposure_vs_distinctiveness.png")
    cvp.to_csv(out / "cost_vs_protection.csv", index=False)
    plot_cost_vs_protection(cvp, out / "fig_extra_cost_vs_protection.png")
    trend.to_csv(out / "trend_level3.csv", index=False)
    write_tex(out / "extra.tex", f_pool, audit, dist, cvp, trend)
    write_md(out / "extra.md", f_pool, audit, trend)

    pub = drive_io.Publisher(grid.results_scratch(scratch) / "published_extra.json", timeout_s, poll_s)
    files = grid.publish_dir(out, L["extra"], pub)
    pub.wait_all()
    print((out / "extra.md").read_text())
    return files
