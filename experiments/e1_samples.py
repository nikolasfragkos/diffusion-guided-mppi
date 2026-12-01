"""Experiment E1: success rate, cost and time per control step against the number of samples N"""

import argparse
import csv
import math
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for env, evaluate and controllers

from controllers import make_alpha
from env import COLOR_REFERENCE, PALETTE, PANEL_SIZE, RESULTS_DIR, save_figure, setup_style
from evaluate import SUMMARY_CSV, evaluate, save_run, test_scenes

E1_NS = (8, 16, 32, 64, 128, 256, 1024)
ALPHA_CSV = RESULTS_DIR / "e1_alpha.csv"
ALPHA_LABEL = r"($\alpha$) Gaussian MPPI"
EXPERT_LABEL = r"expert (2048 $\times$ 3)"


def run_alpha() -> list[dict]:
    """Evaluate alpha on all test scenes for every N and write one summary row per N"""
    scenes = test_scenes()
    rows = []
    for N in E1_NS:
        episodes = evaluate(partial(make_alpha, N=N), scenes, "alpha", {"N": N})
        rows.append({"N": N, **save_run(episodes, f"alpha_N{N}")})
    with ALPHA_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print(f"saved {ALPHA_CSV}")
    return rows


def load_rows(path: Path) -> list[dict]:
    """Summary rows from a CSV, numbers parsed (empty cells become nan)"""
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return [{k: _parse(k, v) for k, v in r.items()} for r in rows]


def _parse(k: str, v: str) -> int | float | str:
    if k == "run":
        return v
    if k in ("N", "n"):
        return int(v)
    return float(v) if v else math.nan


def load_expert() -> dict | None:
    """The "expert" row of the evaluation summary, or None if the expert has not been evaluated"""
    if not SUMMARY_CSV.exists():
        return None
    return next((r for r in load_rows(SUMMARY_CSV) if r["run"] == "expert"), None)


def print_table(label: str, rows: list[dict]) -> None:
    print(f"\n{label}, {rows[0]['n']} test scenes")
    print(f"{'N':>5} {'success':>8} {'collision':>9} {'timeout':>8} {'cost':>16} {'steps':>12} {'ESS':>7} {'ESS/N':>6} {'ms':>6}")
    for r in rows:
        print(
            f"{r['N']:5d} {r['success_rate']:8.1%} {r['collision_rate']:9.1%} {r['timeout_rate']:8.1%} "
            f"{r['mean_cost_success']:8.1f} +- {r['se_cost_success']:4.1f} "
            f"{r['mean_steps_success']:5.1f} +- {r['se_steps_success']:3.1f} "
            f"{r['mean_ess']:7.1f} {r['mean_ess'] / r['N']:6.3f} {r['ms_per_step']:6.2f}"
        )


def plot(series: list[tuple[str, list[dict]]], expert: dict | None = None) -> None:
    """Success rate, cost of successes and time per step against N, one line per (label, rows) entry; expert as a dashed line"""
    setup_style()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FormatStrFormatter, LogLocator, NullFormatter, NullLocator

    fig, (ax_s, ax_c, ax_t) = plt.subplots(
        1, 3, figsize=(3 * PANEL_SIZE, PANEL_SIZE * 0.9), sharex=True, layout="constrained"
    )
    for k, (label, rows) in enumerate(series):
        style = {"color": PALETTE[k], "marker": "o", "markersize": 4, "linewidth": 1.2, "capsize": 2.5, "label": label}
        N = [r["N"] for r in rows]
        p = [r["success_rate"] for r in rows]
        ci = [[pi - r["success_ci_low"] for pi, r in zip(p, rows)], [r["success_ci_high"] - pi for pi, r in zip(p, rows)]]
        ax_s.errorbar(N, p, yerr=ci, **style)
        ax_c.errorbar(N, [r["mean_cost_success"] for r in rows], yerr=[r["se_cost_success"] for r in rows], **style)
        ax_t.plot(N, [r["ms_per_step"] for r in rows], color=style["color"], marker="o", markersize=4, linewidth=1.2)

    if expert is not None:
        ref = {"color": COLOR_REFERENCE, "linestyle": "--", "linewidth": 1.0, "zorder": 1}
        ax_s.axhline(expert["success_rate"], label=EXPERT_LABEL, **ref)
        ax_c.axhline(expert["mean_cost_success"], **ref)
        ax_t.axhline(expert["ms_per_step"], **ref)

    ax_s.set_ylim(-0.05, 1.05)
    ax_s.set_ylabel("success rate")
    ax_s.set_title("(a) success rate, 95% Wilson CI")
    ax_s.legend(loc="lower right")
    ax_c.set_ylabel("cost of successful episodes")
    ax_c.set_title("(b) mean cost $\\pm$ SE")
    ax_t.set_yscale("log")
    ax_t.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax_t.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax_t.yaxis.set_minor_formatter(NullFormatter())
    ax_t.set_ylabel("ms per control step")
    ax_t.set_title("(c) time per control step")

    all_N = sorted({r["N"] for _, rows in series for r in rows})
    ax_t.set_xscale("log", base=2)
    for ax in (ax_s, ax_c, ax_t):
        ax.xaxis.set_major_locator(FixedLocator(all_N))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([str(n) for n in all_N])
        ax.set_xlabel("samples per control step $N$")
    save_figure(fig, "e1_samples", (".png", ".pdf"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E1: MPPI performance against the number of samples N")
    parser.add_argument("--plot-only", action="store_true", help="skip the runs and redraw from the CSV files")
    args = parser.parse_args()

    alpha = load_rows(ALPHA_CSV) if args.plot_only else run_alpha()
    series = [(ALPHA_LABEL, alpha)]
    for label, rows in series:
        print_table(label, rows)
    expert = load_expert()
    if expert is not None:
        print(
            f"\nexpert: success {expert['success_rate']:.1%}, cost {expert['mean_cost_success']:.1f} +- "
            f"{expert['se_cost_success']:.1f}, steps {expert['mean_steps_success']:.1f}, "
            f"ESS {expert['mean_ess']:.1f}, {expert['ms_per_step']:.2f} ms"
        )
    plot(series, expert)
