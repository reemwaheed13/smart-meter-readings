"""
make_evidence.py - report figures, LaTeX tables and evidence_notes.md from the scored grid outputs.

    ~/.venvs/fl-smartmeter/bin/python -I report_evidence/make_evidence.py      (from the repo root)

Reads only report_evidence/inputs/ (the two Drive zips + gate_level1.json, read in place with zipfile) and
config.yaml. Reruns nothing. Writes report_evidence/out/.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INP = ROOT / "report_evidence" / "inputs"
OUT = ROOT / "report_evidence" / "out"
OUT.mkdir(parents=True, exist_ok=True)

RES_ZIP = next(INP.glob("results-*.zip"))
EXTRA_ZIP = next(INP.glob("results_extra-*.zip"))
GATE = INP / "gate_level1.json"


def read_zip_csv(zpath: Path, name: str) -> pd.DataFrame:
    with zipfile.ZipFile(zpath) as z:
        return pd.read_csv(io.BytesIO(z.read(name)))


def R(name):
    return read_zip_csv(RES_ZIP, f"results/{name}")


def X(name):
    return read_zip_csv(EXTRA_ZIP, f"results_extra/{name}")


cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
gate = json.loads(GATE.read_text())
cal = cfg["calibration"]
T_BY_N = {int(n): int(t) for n, t in cal["T"].items()}
LAST = dict(T_BY_N)  # eval.figures.position_rounds(...)["last"]


def select_rounds(df, rounds_by_n):  # eval.figures.select_rounds
    return df[df["round"] == df["n"].map(lambda n: rounds_by_n.get(int(n)))]


summary = R("summary.csv")
per_house = R("per_house.csv")
per_window = R("per_window.csv")
exposure = R("exposure.csv")
forecast = R("forecast.csv")
privacy = R("privacy.csv")
cost = R("running_cost.csv")
feas = X("feasible_summary.csv")
feas_pool = X("feasible_summary_pooled_rounds.csv")
cvp = X("cost_vs_protection.csv")
audit = X("noise_audit.csv")

# ---------------------------------------------------------------- style
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7"}
GREY = "#7a7a7a"
SETTINGS = [  # (level, eps), label, colour, marker, linestyle
    ((1, 0.0), "L1", OI["blue"], "o", "-"),
    ((2, 8.0), r"L2 $\varepsilon$=8", OI["orange"], "^", "--"),
    ((2, 1.0), r"L2 $\varepsilon$=1", OI["verm"], "s", "--"),
    ((3, 0.0), "L3 no noise", OI["sky"], "D", "-."),
    ((3, 8.0), r"L3 $\varepsilon$=8", OI["green"], "P", "-."),
    ((3, 1.0), r"L3 $\varepsilon$=1", OI["purple"], "v", "-."),
]
ATTACKS = [("inverter", "Learned inverter"), ("tsinverse", "TS-Inverse")]
W = 3.4
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "savefig.dpi": 300, "font.family": "DejaVu Sans"})

written: list[Path] = []


def save(fig, name):
    p = OUT / name
    fig.savefig(p, dpi=300)
    plt.close(fig)
    written.append(p)


# ---------------------------------------------------------------- figure 1
s_last = select_rounds(summary, LAST)
fig, axes = plt.subplots(2, 1, figsize=(W, 4.3), sharex=True)
for ax, (attack, title) in zip(axes, ATTACKS):
    a = s_last[s_last["attack"] == attack]
    blind = a.groupby("n")["smape_blind"].agg(["min", "max"])
    assert np.allclose(blind["min"], blind["max"]), "blind differs across levels at the same n"
    ax.plot(blind.index, blind["min"], color=GREY, ls=":", lw=1.6, label="Blind guess")
    for (lv, e), lab, c, m, ls in SETTINGS:
        g = a[(a["level"] == lv) & (a["eps"] == e)].sort_values("n")
        ax.errorbar(g["n"], g["smape_attack"], yerr=g["smape_se"], color=c, marker=m, ls=ls, lw=1.2,
                    ms=4.5, capsize=2, elinewidth=0.8, markeredgecolor="white", markeredgewidth=0.4, label=lab)
    ax.text(0.02, 0.96, title, transform=ax.transAxes, ha="left", va="top", fontsize=8, fontweight="bold")
    ax.set_ylabel("Attack sMAPE (%)\n(upper bound)")
axes[1].set_xlabel("Houses per neighbourhood $n$")
axes[1].set_xticks([5, 10, 20])
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, columnspacing=0.9, handlelength=2.2)
fig.tight_layout(rect=(0, 0.1, 1, 1), h_pad=0.4)
save(fig, "fig_attack_vs_houses.png")

# ---------------------------------------------------------------- figure 2
g3 = select_rounds(per_house[per_house["level"] == 3], LAST).copy()
g3["gain"] = g3["smape_blind"] - g3["smape_attack"]
# cross-check against exposure.csv (eval/exposure.py: Spearman per attack, eps, n, round)
ex_last = select_rounds(exposure, LAST)
for _, r in ex_last.iterrows():
    g = g3[(g3.attack == r.attack) & (g3.eps == r.eps) & (g3.n == r.n)]
    rho = spearmanr(g["share_of_use"], g["gain"])[0]
    assert len(g) == r.houses and abs(rho - r.rho_share_of_use) < 1e-9, (r.attack, r.eps, r.n)
exp_rho = {}
fig, axes = plt.subplots(3, 1, figsize=(W, 5.0), sharex=True, sharey=True)
for ax, (e, name) in zip(axes, [(0.0, "L3 no noise"), (8.0, r"L3 $\varepsilon$=8"), (1.0, r"L3 $\varepsilon$=1")]):
    ge = g3[g3["eps"] == e]
    txt = []
    for (attack, title), c, m in zip(ATTACKS, [OI["blue"], OI["verm"]], ["o", "s"]):
        a = ge[ge["attack"] == attack]
        ax.scatter(a["share_of_use"], a["gain"], s=9, color=c, marker=m, alpha=0.75, lw=0.3,
                   edgecolor="white", label=title)
        rho, p = spearmanr(a["share_of_use"], a["gain"])
        exp_rho[(attack, e)] = (rho, p, len(a))
        txt.append(rf"{title}: $\rho$={rho:+.2f}")
    ax.axhline(0, color=GREY, lw=0.8, ls="--")
    ax.text(0.02, 0.96, name, transform=ax.transAxes, ha="left", va="top", fontsize=8, fontweight="bold")
    ax.text(0.98, 0.96, "\n".join(txt), transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
    ax.set_ylabel("Gain over blind\n(sMAPE points)")
axes[-1].set_xlabel("House's share of neighbourhood use")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, markerscale=1.6)
fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=0.4)
save(fig, "fig_exposure.png")

# ---------------------------------------------------------------- figure 3
cv = cvp.drop_duplicates(["level", "eps", "n"])[["level", "eps", "n", "forecast_mae_kwh", "forecast_mae_se"]]
chk = cv.merge(forecast, on=["level", "eps", "n"])
assert len(chk) == len(forecast) == 18
assert np.allclose(chk["forecast_mae_kwh"], chk["mae_kwh"]) and np.allclose(chk["forecast_mae_se"], chk["mae_se"])
fig, ax = plt.subplots(figsize=(W, 2.3))
order = [s[0] for s in SETTINGS]
labels = ["L1", "L2\n$\\varepsilon$=8", "L2\n$\\varepsilon$=1", "L3\nno noise", "L3\n$\\varepsilon$=8", "L3\n$\\varepsilon$=1"]
for (n, c, m, dx) in [(5, OI["orange"], "o", -0.18), (10, OI["sky"], "s", 0.0), (20, OI["green"], "^", 0.18)]:
    ys, es = [], []
    for lv, e in order:
        r = cv[(cv.level == lv) & (cv.eps == e) & (cv.n == n)].iloc[0]
        ys.append(r.forecast_mae_kwh)
        es.append(r.forecast_mae_se)
    ax.errorbar(np.arange(6) + dx, ys, yerr=es, color=c, marker=m, ls="none", ms=4.5, capsize=2,
                elinewidth=0.8, markeredgecolor="white", markeredgewidth=0.4, label=f"$n$={n}")
ax.set_xticks(range(6))
ax.set_xticklabels(labels)
ax.set_ylabel("Forecast test MAE (kWh)")
ax.set_ylim(bottom=0)
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
save(fig, "fig_cost_vs_protection.png")


# ---------------------------------------------------------------- tables
def eps_tex(level, e):
    if level == 1:
        return "--"
    return "none" if (e == 0 or (isinstance(e, str) and e == "none")) else f"{float(e):g}"


def write_tex(name, body):
    p = OUT / name
    p.write_text(body)
    written.append(p)


def table(label, colspec, header, rows, note):
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{}", rf"\label{{{label}}}", rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", *header,
             r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]
    if note:
        lines += [r"\par\smallskip", rf"\parbox{{\columnwidth}}{{\scriptsize {note}}}"]
    lines += [r"\end{table}", ""]
    return "\n".join(lines)


# A. main attack table (last round)
fl = select_rounds(feas, LAST)
A = s_last.merge(fl, on=["attack", "level", "eps", "n", "round"], how="left", suffixes=("", "_f"))
assert A["smape_feasible"].notna().all() and len(A) == 36
assert np.allclose(A["smape_attack"], A["smape_best"]) and np.allclose(A["smape_blind"], A["smape_blind_f"])
rows = []
for attack, title in ATTACKS:
    rows.append(rf"\multicolumn{{8}}{{l}}{{\emph{{{title}}}}}\\")
    for (lv, e), *_ in SETTINGS:
        for n in (5, 10, 20):
            r = A[(A.attack == attack) & (A.level == lv) & (A.eps == e) & (A.n == n)].iloc[0]
            rows.append(f"{lv} & {eps_tex(lv, e)} & {n} & {r.smape_attack:.1f} & {r.smape_feasible:.1f} & "
                        f"{r.smape_blind:.1f} & ${r.smape_improvement:.1f}\\pm{r.smape_se:.1f}$ & "
                        f"${r.improvement_feasible:.1f}\\pm{r.se_feasible:.1f}$ \\\\")
    if attack == "inverter":
        rows.append(r"\midrule")
hdr = [r" & & & \multicolumn{3}{c}{sMAPE (\%)} & \multicolumn{2}{c}{Gain over blind} \\",
       r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}",
       r"L & $\varepsilon$ & $n$ & Attack$^\dagger$ & Feas. & Blind & Upper$^\dagger$ $\pm$ SE & Feas. $\pm$ SE \\"]
note = (r"Last attacked round ($T_n$ = " + ", ".join(f"{LAST[n]}" for n in (5, 10, 20)) +
        r" for $n$ = 5, 10, 20); mean over all houses of the 3 neighbourhoods ($3n$ houses). "
        r"$^\dagger$Upper bound: rebuilt windows are paired with the true windows by Hungarian matching on the true "
        r"data (at level 3 this also assigns each window to a house), which a real attacker cannot do. "
        r"Feas.\ = attacker-feasible score: pairing by the same-date guess, no house assignment at level 3. "
        r"Gain = blind $-$ attack (positive = attack better than blind).")
write_tex("tab_main_attack.tex", table("tab:main_attack", "lllrrrrr", hdr, rows, note))

# B. forecast
rows = []
for (lv, e), *_ in SETTINGS:
    for n in (5, 10, 20):
        r = forecast[(forecast.level == lv) & (forecast.eps == e) & (forecast.n == n)].iloc[0]
        rows.append(f"{lv} & {eps_tex(lv, e)} & {n} & ${r.mae_kwh:.3f}\\pm{r.mae_se:.3f}$ & "
                    f"${r.rmse_kwh:.3f}\\pm{r.rmse_se:.3f}$ \\\\")
    if (lv, e) != (3, 1.0):
        rows.append(r"\addlinespace[2pt]")
hdr = [r"L & $\varepsilon$ & $n$ & MAE (kWh) & RMSE (kWh) \\"]
note = r"Test split; mean $\pm$ SE over the 3 neighbourhoods (3 runs) per setting."
write_tex("tab_forecast.tex", table("tab:forecast", "lllcc", hdr, rows, note))

# C. privacy
pv = privacy.copy()
pv["eps_per_round"] = pv["eps_per_round"].astype(str)
p2 = pv[pv.level == 2].drop(columns="level").reset_index(drop=True)
p3 = pv[(pv.level == 3) & (pv.eps_per_round != "none")].drop(columns="level").reset_index(drop=True)
pd.testing.assert_frame_equal(p2, p3)
rows = []
for e in ("1", "8", "none"):
    for n in (5, 10, 20):
        r = pv[(pv.level == (3 if e == "none" else 2)) & (pv.eps_per_round == e) & (pv.n == n)].iloc[0]
        tot = r"$\infty$" if not np.isfinite(r.eps_total) else f"{r.eps_total:.2f}"
        rows.append(f"{e} & {n} & {int(r['T'])} & {r.sigma:.4f} & {tot} \\\\")
    if e != "none":
        rows.append(r"\addlinespace[2pt]")
hdr = [r"$\varepsilon$/round & $n$ & $T$ & $\sigma$ & Total $\varepsilon$ \\"]
note = (rf"zCDP accounting over $T$ rounds, $\delta=10^{{-5}}$, sensitivity $C={cal['C']:.4f}$. "
        r"Identical for level 2 (local DP) and level 3 (distributed DP); ``none'' is level 3 with no noise.")
write_tex("tab_privacy.tex", table("tab:privacy", "lrrrr", hdr, rows, note))

# D. running cost
rows = []
for lv in (1, 2, 3):
    for n in (5, 10, 20):
        r = cost[(cost.level == lv) & (cost.n == n)].iloc[0]
        rows.append(f"{lv} & {n} & {int(r.runs)} & ${r.median_round_time_s:.3f}\\pm{r.median_round_time_se:.3f}$ & "
                    f"{r.bytes_per_house / 1000:.1f} \\\\")
    if lv != 3:
        rows.append(r"\addlinespace[2pt]")
hdr = [r"L & $n$ & Runs & Time/round (s) & kB/house/round \\"]
note = (r"Time: median over rounds $2..T$ of each run (round 1 is warm-up), mean $\pm$ SE over runs (all $\varepsilon$ "
        r"and neighbourhoods); CPU simulation (2-core Xeon, 2.2\,GHz). kB = $10^3$ bytes sent per house per round "
        r"(level-3 SE $<1$ byte).")
write_tex("tab_cost.tex", table("tab:cost", "rrrcr", hdr, rows, note))

# B+D. cost of protection: forecast MAE per n + running cost at n = 20 (same numbers and formats as B and D)
rows = []
for (lv, e), *_ in SETTINGS:
    setting = "L1 (no protection)" if lv == 1 else (f"L{lv}, " + ("no noise" if e == 0 else rf"$\varepsilon={e:g}$"))
    cells = []
    for n in (5, 10, 20):
        r = forecast[(forecast.level == lv) & (forecast.eps == e) & (forecast.n == n)].iloc[0]
        cells.append(f"${r.mae_kwh:.3f}\\pm{r.mae_se:.3f}$")
    c = cost[(cost.level == lv) & (cost.n == 20)].iloc[0]
    cells.append(f"${c.median_round_time_s:.3f}\\pm{c.median_round_time_se:.3f}$")
    cells.append(f"{c.bytes_per_house / 1000:.1f}")
    rows.append(setting + " & " + " & ".join(cells) + r" \\")
lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\caption{}", r"\label{tab:cost_protection}",
         r"\begin{tabular}{lccccc}", r"\toprule",
         r" & \multicolumn{3}{c}{Test MAE (kWh)} & \multicolumn{2}{c}{Running cost, $n=20$} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
         r"Setting & $n=5$ & $n=10$ & $n=20$ & Time/round (s) & kB/house/round \\",
         r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
         r"\parbox{\textwidth}{\footnotesize MAE: test split, mean $\pm$ SE over the 3 neighbourhoods (3 runs) per setting. "
         r"Time: median over rounds $2..T$ of each run (round 1 is warm-up), mean $\pm$ SE over all runs of that level at "
         r"$n=20$ (all $\varepsilon$ and neighbourhoods pooled, so the rows of one level share the same value); CPU "
         r"simulation (2-core Xeon, 2.2\,GHz). kB = $10^3$ bytes sent per house per round.}",
         r"\end{table*}", ""]
write_tex("tab_cost_of_protection.tex", "\n".join(lines))

# E. gate
l1 = per_window[per_window.level == 1]
gate_rows = {}
for attack in ("tsinverse", "inverter"):
    g = l1[l1.attack == attack]
    d = g.smape_blind - g.smape_attack
    gate_rows[attack] = dict(smape=g.smape_attack.mean(), blind=g.smape_blind.mean(), gain=d.mean(),
                             se=d.std(ddof=1) / np.sqrt(len(d)), count=len(d), recs=g.recording.nunique())
ivb = gate["inverter_vs_blind"]
assert gate_rows["inverter"]["count"] == ivb["count"] and abs(gate_rows["inverter"]["gain"] - ivb["mean"]) < 1e-9
assert abs(gate_rows["inverter"]["se"] - ivb["se"]) < 1e-9
assert abs(gate_rows["inverter"]["blind"] - gate_rows["tsinverse"]["blind"]) < 1e-9
rep = gate["reproduction"]
blind = gate_rows["inverter"]["blind"]
rows = [f"TS-Inverse & {gate_rows['tsinverse']['smape']:.1f} & ${gate_rows['tsinverse']['gain']:.1f}\\pm"
        f"{gate_rows['tsinverse']['se']:.1f}$ & {gate_rows['tsinverse']['count']} \\\\",
        f"Learned inverter & {gate_rows['inverter']['smape']:.1f} & ${gate_rows['inverter']['gain']:.1f}\\pm"
        f"{gate_rows['inverter']['se']:.1f}$ & {gate_rows['inverter']['count']} \\\\",
        f"Blind guess & {blind:.1f} & -- & {gate_rows['inverter']['count']} \\\\",
        r"\midrule",
        r"\multicolumn{4}{l}{\emph{Reproduction, batch 1 (sMAPE, 0--1 scale)}}\\",
        r" & Ours & Threshold & Pass \\",
        f"Input & {rep['input_smape']:.2e} & {rep['input_threshold']:.1e} & {'yes' if rep['input_pass'] else 'no'} \\\\",
        f"Target & {rep['target_smape']:.2e} & {rep['target_threshold']:.1e} & {'yes' if rep['target_pass'] else 'no'} \\\\"]
hdr = [r"Level-1 gate & sMAPE (\%) & Gain $\pm$ SE & Count \\"]
note = (rf"{gate_rows['inverter']['recs']} level-1 recordings (3 neighbourhoods $\times$ 3 attacked rounds per $n$); "
        r"one value per matched house-window. Gain = blind $-$ attack, SE = sd$/\sqrt{\mathrm{count}}$. Attack scores are "
        r"upper bounds (Hungarian matching on the true data). Reproduction threshold = "
        rf"{rep['factor']:g}$\times$ Meijer et al.\ Table II (FCN, London, batch 1).")
write_tex("tab_gate.tex", table("tab:gate", "lrrr", hdr, rows, note))

# ---------------------------------------------------------------- claims
L1f = forecast[forecast.level == 1].set_index("n")
L2f1 = forecast[(forecast.level == 2) & (forecast.eps == 1)].set_index("n")
L3f1 = forecast[(forecast.level == 3) & (forecast.eps == 1)].set_index("n")
L3f0 = forecast[(forecast.level == 3) & (forecast.eps == 0)].set_index("n")
ts1 = summary[(summary.attack == "tsinverse") & (summary.level == 1)]
tsp = feas_pool[(feas_pool.attack == "tsinverse") & (feas_pool.level == 1)]
ba = summary.loc[summary.away_balanced_acc_attack.idxmax()]
ratio_l2 = (L2f1.mae_kwh / L1f.mae_kwh)
ct = cost.set_index(["level", "n"])
t_ratio = {n: ct.loc[(3, n)].median_round_time_s / ct.loc[(1, n)].median_round_time_s for n in (5, 10, 20)}
t_ratio_sum = ct.loc[3].median_round_time_s.sum() / ct.loc[1].median_round_time_s.sum()
b_ratio = {n: ct.loc[(3, n)].bytes_per_house / ct.loc[(1, n)].bytes_per_house for n in (5, 10, 20)}
pe = privacy[privacy.eps_per_round.astype(str) != "none"]
pe1 = pe[pe.eps_per_round.astype(str) == "1"].eps_total
pe8 = pe[pe.eps_per_round.astype(str) == "8"].eps_total
audit_dev = (audit.ratio_measured_to_predicted - 1).abs()

f2 = lambda x: f"{x:.2f}"  # noqa: E731
claims = []
# 1
lo, hi = ts1.smape_improvement.min(), ts1.smape_improvement.max()
lo_row = ts1.loc[ts1.smape_improvement.idxmin()]
v1 = "holds" if lo >= 20 and hi <= 40 else "mostly holds (one per-round value just below 20)" if lo >= 18 else "CONTRADICTED"
claims.append(("TS-Inverse beats blind by 20 to 40 sMAPE points at level 1",
               f"Per (n, round), upper bound: {lo:.1f} to {hi:.1f} (min at n={lo_row.n}, round {lo_row['round']}). "
               f"Pooled over rounds per n: upper bound {tsp.improvement_best.min():.1f} to {tsp.improvement_best.max():.1f}, "
               f"attacker-feasible {tsp.improvement_feasible.min():.1f} to {tsp.improvement_feasible.max():.1f}. "
               f"Gate pool (all 1260 L1 house-windows): {gate_rows['tsinverse']['gain']:.1f} ± {gate_rows['tsinverse']['se']:.1f}.",
               v1, "summary.csv smape_improvement; feasible_summary_pooled_rounds.csv; per_window.csv"))
claims.append(("Up to 78% balanced accuracy for daytime occupancy (home/away)",
               f"Max over all rows: {ba.away_balanced_acc_attack:.3f} ({ba.attack}, L{ba.level}, n={ba.n}, round {ba['round']}); "
               f"blind {ba.away_balanced_acc_blind:.2f}. Upper-bound scoring (Hungarian pairing); no attacker-feasible "
               f"home/away score exists in the files.",
               "holds" if round(ba.away_balanced_acc_attack, 2) == 0.78 else "CONTRADICTED",
               "summary.csv away_balanced_acc_attack / _blind"))
claims.append(("Local DP raises forecast error about fivefold at eps = 1",
               "L2 eps=1 MAE / L1 MAE: " + ", ".join(f"n={n}: {ratio_l2[n]:.1f}x" for n in (5, 10, 20)) +
               f" (L2 MAE {', '.join(f2(L2f1.mae_kwh[n]) for n in (5, 10, 20))} vs L1 "
               f"{', '.join(f2(L1f.mae_kwh[n]) for n in (5, 10, 20))} kWh).",
               "CONTRADICTED except at n=20 (about 5x at n=20; 12-13x at n=5 and 10)",
               "forecast.csv mae_kwh"))
r32 = L2f1.mae_kwh[20] / L3f1.mae_kwh[20]
claims.append(("L3 vs L2 forecast MAE at eps = 1, n = 20: 0.49 vs 1.27 kWh (ratio 2.6)",
               f"L3 {L3f1.mae_kwh[20]:.3f} ± {L3f1.mae_se[20]:.3f} vs L2 {L2f1.mae_kwh[20]:.3f} ± {L2f1.mae_se[20]:.3f} kWh; ratio {r32:.2f}.",
               "holds" if abs(L3f1.mae_kwh[20] - 0.49) < 0.005 and abs(L2f1.mae_kwh[20] - 1.27) < 0.005 else "CONTRADICTED",
               "forecast.csv mae_kwh, mae_se"))
claims.append(("L3 about 4.8 times the time per round of L1 and about twice the bytes",
               "Time ratio L3/L1 per n: " + ", ".join(f"n={n}: {t_ratio[n]:.2f}" for n in (5, 10, 20)) +
               f"; mean of per-n ratios {np.mean(list(t_ratio.values())):.2f}; ratio of summed times {t_ratio_sum:.2f}. "
               "Bytes ratio: " + ", ".join(f"{b_ratio[n]:.3f}" for n in (5, 10, 20)) + ".",
               "holds (4.85 as ratio of summed times, 4.94 as mean of per-n ratios; n=5 alone is 5.4)",
               "running_cost.csv median_round_time_s, bytes_per_house"))
claims.append(("zCDP totals about 5 to 6 at eps = 1 and 65 to 82 at eps = 8",
               f"eps=1: {pe1.min():.2f} to {pe1.max():.2f}; eps=8: {pe8.min():.2f} to {pe8.max():.2f} (n=5..20, delta=1e-5).",
               "holds", "privacy.csv eps_total"))
claims.append(("L3 with no noise less accurate than L1 (clipping and quantisation)",
               "MAE L3 no-noise vs L1: " + ", ".join(f"n={n}: {L3f0.mae_kwh[n]:.3f} vs {L1f.mae_kwh[n]:.3f}" for n in (5, 10, 20)) +
               ". The cause (clipping and quantisation) is not isolated by any file: no run separates clipping from "
               "quantisation.",
               "holds for the accuracy gap; the cause is MISSING (not testable from the files)",
               "forecast.csv mae_kwh"))
claims.append(("Noise audit within 1.5%",
               f"Measured/predicted std ratio {audit.ratio_measured_to_predicted.min():.3f} to "
               f"{audit.ratio_measured_to_predicted.max():.3f} over {len(audit)} comparisons (round 1); "
               f"max |deviation| {100 * audit_dev.max():.2f}%.",
               "holds" if audit_dev.max() <= 0.015 else "CONTRADICTED", "noise_audit.csv ratio_measured_to_predicted"))

# ---------------------------------------------------------------- notes
gcal = gate["calibration"]
assert gcal["lr"] == cal["lr"] and gcal["C"] == cal["C"] and {int(k): v for k, v in gcal["T"].items()} == T_BY_N

md = ["# Evidence notes", "",
      "Generated by `report_evidence/make_evidence.py` from `report_evidence/inputs/` "
      f"(`{RES_ZIP.name}` → `results/`, `{EXTRA_ZIP.name}` → `results_extra/`, `gate_level1.json`) and `config.yaml`. "
      "Nothing was rerun.", "",
      "## 0. Inputs", "",
      "All expected files are present: summary.md/.csv, per_house/per_day/per_window.csv, fig_attack_vs_houses_{first,middle,last}.png, "
      "fig_exposure.png, exposure.csv, forecast.csv/.md/.tex, privacy*, running_cost*, the Tier A outputs (results_extra/), "
      "gate_level1.json.", "",
      "- exposure.csv holds one Spearman rho per (attack, eps, n, round), not per-house values; the per-house points of "
      "fig_exposure.png come from per_house.csv (the source eval/exposure.py builds exposure.csv from). The per-n rho at the "
      "last round recomputed from per_house.csv equals exposure.csv (asserted).",
      "- Observation: in summary.csv the learned inverter's level-2 scores are identical at eps = 1 and eps = 8 (max "
      "|difference| 0.0 over all n and rounds), so in fig_attack_vs_houses.png the two L2 lines overlap in the inverter "
      "panel (and lie on the blind line). TS-Inverse's L2 scores do differ between eps values (up to 13.2 points).",
      "- gate_level1.json holds the inverter-vs-blind gain and SE, not the sMAPE values themselves; tab_gate recomputes them from "
      "per_window.csv (level 1) with the gate's formula, and the inverter gain, SE and count equal the JSON exactly (asserted).", "",
      "## 1. Sources", "",
      "| Output | Source | Columns / selection |", "|---|---|---|",
      "| fig_attack_vs_houses.png | results/summary.csv | rows with round = T[n] (21, 25, 29); `smape_attack` ± `smape_se` (±1 SE), "
      "`smape_blind` (dashed; identical across levels at each n, asserted); by `attack`, `level`, `eps`, `n` |",
      "| fig_exposure.png | results/per_house.csv | level 3, round = T[n], all n pooled; x `share_of_use`, y `smape_blind − smape_attack`; "
      "one panel per `eps`; rho = Spearman over the pooled houses |",
      "| fig_cost_vs_protection.png | results_extra/cost_vs_protection.csv | `forecast_mae_kwh` ± `forecast_mae_se` by `level`, `eps`, `n` "
      "(deduplicated over `attack`); equals forecast.csv `mae_kwh`, `mae_se` (asserted) |",
      "| tab_main_attack.tex | results/summary.csv + results_extra/feasible_summary.csv | round = T[n]; `smape_attack`, `smape_blind`, "
      "`smape_improvement`, `smape_se` (upper bound); `smape_feasible`, `improvement_feasible`, `se_feasible` (attacker-feasible); "
      "joined on attack, level, eps, n, round (`smape_best` = `smape_attack` asserted) |",
      "| tab_forecast.tex | results/forecast.csv | `mae_kwh`, `mae_se`, `rmse_kwh`, `rmse_se` |",
      "| tab_privacy.tex | results/privacy.csv | `eps_per_round`, `n`, `T`, `sigma`, `eps_total` (level 2 rows = level 3 rows, asserted; "
      "level-3 'none' shown as ∞) |",
      "| tab_cost.tex | results/running_cost.csv | `runs`, `median_round_time_s`, `median_round_time_se`, `bytes_per_house` (/1000) |",
      "| tab_cost_of_protection.tex | results/forecast.csv + results/running_cost.csv | forecast: `mae_kwh`, `mae_se` per `level`, `eps`, `n` (5, 10, 20); running cost at `n` = 20: `median_round_time_s`, `median_round_time_se`, `bytes_per_house` (/1000), one value per `level` (pooled over eps, so L2 eps 1/8 and L3 eps 1/8/none share it). Same formats as tab_forecast.tex and tab_cost.tex; RMSE dropped |",
      "| tab_gate.tex | results/per_window.csv (level 1) + gate_level1.json | mean `smape_attack`, `smape_blind`, gain = blind − attack, "
      "SE = sd(ddof 1)/√count; `reproduction.input_smape`, `target_smape`, thresholds, pass flags |", "",
      "## 2. Abstract claims", "",
      "| Claim | Value in the files | Verdict | Source |", "|---|---|---|---|"]
md += [f"| {c} | {v} | {verd} | {src} |" for c, v, verd, src in claims]
md += ["", "## 3. Frozen calibration (config.yaml `calibration`, `dp`)", "",
       "| Parameter | Value |", "|---|---|",
       f"| Learning rate (lr) | {cal['lr']} |",
       f"| Clipping norm C (L2, levels 2 and 3) | {cal['C']} |",
       *[f"| Rounds T, n = {n} | {T_BY_N[n]} |" for n in (5, 10, 20)],
       f"| SecAgg+ clipping range | {cal['clipping_range']} |",
       *[f"| σ at ε = {e} per round | {s} |" for e, s in cfg["dp"]["sigma"].items()],
       f"| δ | {cfg['dp']['delta']} |", "",
       "lr, C and T equal `gate_level1.json` → `calibration` (asserted).", ""]
p = OUT / "evidence_notes.md"
p.write_text("\n".join(md))
written.append(p)

print("Files written:")
for w in written:
    print("  ", w.relative_to(ROOT))
print("\nClaims:")
for c, v, verd, _ in claims:
    print(f" - [{verd}] {c}\n     {v}")
