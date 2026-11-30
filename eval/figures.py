"""
figures.py - the main results figure: attack error vs number of houses,
one line per protection level and epsilon, one panel per attack.

    python -m eval.figures --results results [--round 1 | --positions]

Lower sMAPE = attack rebuilt the curves better. The grey dashed line is blind guessing:
a line at or above it means the attack learned nothing useful.
Writes results/fig_attack_vs_houses_r{round}.png, or with --positions (the full grid's Figure 1) one figure per
attacked round position, results/fig_attack_vs_houses_{first,middle,last}.png: rounds 1, (T+1)//2 and T, where T
depends on n (config.yaml calibration.T), so each n contributes its own round number.
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# fixed order: same setting always gets the same colour and marker
SERIES = [
    ((1, 0.0), "Level 1, no protection", "#257de0", "o"),
    ((2, 1.0), "Level 2, local DP ε=1", "#f47230", "s"),
    ((2, 8.0), "Level 2, local DP ε=8", "#00b894", "^"),
    ((3, 0.0), "Level 3, SecAgg+ no noise", "#f2a600", "D"),
    ((3, 1.0), "Level 3, SecAgg+ ε=1", "#ee7fac", "v"),
    ((3, 8.0), "Level 3, SecAgg+ ε=8", "#008a17", "P"),
]
INK, QUIET, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


POSITIONS = ("first", "middle", "last")


def position_rounds(T_by_n: dict) -> dict:
    """{position: {n: round}}: the attacked rounds 1, (T+1)//2 and T of each n (train.recorder.rounds_to_record)."""
    T_by_n = {int(n): int(T) for n, T in T_by_n.items()}
    return {"first": {n: 1 for n in T_by_n}, "middle": {n: (T + 1) // 2 for n, T in T_by_n.items()},
            "last": dict(T_by_n)}


def select_rounds(summary, rounds_by_n: dict):
    """The rows whose round is rounds_by_n[n] for their n."""
    want = summary["n"].map(lambda n: rounds_by_n.get(int(n)))
    return summary[summary["round"] == want]


def plot(summary, path, rnd, label=None):
    """rnd: one round number, or {n: round} (a round position, label e.g. "first")."""
    if isinstance(rnd, dict):
        s = select_rounds(summary, rnd)
        label = label or ", ".join(f"n={n}: {r}" for n, r in sorted(rnd.items()))
    else:
        s = summary[summary["round"] == rnd]
        label = label or str(rnd)
    attacks = [a for a in ("inverter", "tsinverse") if a in set(s["attack"])]
    titles = {"inverter": "Learned inverter", "tsinverse": "TS-Inverse"}
    fig, axes = plt.subplots(1, len(attacks), figsize=(5 * len(attacks), 3.8), sharey=True, squeeze=False)
    for ax, attack in zip(axes[0], attacks):
        a = s[s["attack"] == attack]
        blind = a.groupby("n")["smape_blind"].mean()
        ax.plot(blind.index, blind.values, color=QUIET, linestyle="--", linewidth=1.5, label="Blind guess")
        for (level, eps), label, color, marker in SERIES:
            g = a[(a["level"] == level) & (a["eps"] == eps)].sort_values("n")
            if g.empty:
                continue
            ax.errorbar(g["n"], g["smape_attack"], yerr=2 * g["smape_se"].fillna(0), color=color,
                        marker=marker, markersize=6, linewidth=2, capsize=3,
                        markeredgecolor="white", markeredgewidth=0.8, label=label)
        ax.set_title(titles[attack], loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Houses in the neighbourhood", color=INK)
        ax.set_xticks(sorted(a["n"].unique()))
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0][0].set_ylabel("Attack sMAPE (%), lower = more leakage", color=INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle(f"How well each attack rebuilds a house's curve (round {label}); bars = ±2 SE",
                 x=0.02, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_positions(summary, out_dir, T_by_n: dict) -> list[str]:
    """Figure 1 of the full grid: one figure per attacked round position (first, (T+1)//2, T). Returns the paths."""
    paths = []
    for pos, rounds in position_rounds(T_by_n).items():
        path = os.path.join(out_dir, f"fig_attack_vs_houses_{pos}.png")
        tag = {"first": "1", "middle": "(T+1)//2", "last": "T"}[pos]
        plot(summary, path, rounds, label=f"{tag}: " + ", ".join(f"n={n}→{r}" for n, r in sorted(rounds.items())))
        paths.append(path)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--round", type=int, default=None, help="default: every attacked round")
    ap.add_argument("--positions", action="store_true",
                    help="one figure per round position (first, (T+1)//2, T) with T[n] from config.yaml")
    args = ap.parse_args(argv)
    summary = pd.read_csv(os.path.join(args.results, "summary.csv"))
    if args.positions:
        import common
        for path in plot_positions(summary, args.results, common.load_config()["calibration"]["T"]):
            print(f"wrote {path}")
        return
    rounds = [args.round] if args.round else sorted(summary["round"].unique())
    for r in rounds:
        path = os.path.join(args.results, f"fig_attack_vs_houses_r{r}.png")
        plot(summary, path, r)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
