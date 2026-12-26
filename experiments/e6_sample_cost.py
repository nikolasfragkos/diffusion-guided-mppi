"""Projection from E6: the success each controller could reach in one control period if a sample cost more to simulate"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for env and evaluate

from e1_samples import ALPHA_LABEL, BETA_LABEL, GAMMA_LABEL, _write_rows
from e2_ood import load_episodes
from e5_dial import COLORS, _read
from e6_unicycle import E6_ANNEAL, E6_DIR, E6_LARGE_ANNEAL, E6_LARGE_N, E6_NS, E6_TIMING_CSV, RUNS
from env import COLOR_LINE, DT, PALETTE, PANEL_SIZE, RESULTS_DIR, H, save_figure, setup_style
from evaluate import summarize
from flow_policy import EULER_STEPS

BUDGET_MS = 1e3 * DT  # control period
ASSUMED_MS = (0.1, 1.0, 2.0, 5.0, 10.0, 20.0)  # assumed cost of one sample, besides today's
MIN_SUCCESS = 0.9
SAMPLE_COST_CSV = RESULTS_DIR / "e6_sample_cost.csv"
LABELS = {
    "alpha": ALPHA_LABEL,
    "dial": rf"($\delta$) annealed, $I$ = {E6_ANNEAL} ({E6_LARGE_ANNEAL} at $N$ = {E6_LARGE_N})",
    "gamma": GAMMA_LABEL,
}
CURVE_STYLE = {"alpha": {"linewidth": 3.0}, "dial": {"linewidth": 1.6}, "gamma": {"linewidth": 1.4, "linestyle": "--"}}  # the curves overlap
BAND_ALPHA = 0.18  # Wilson intervals


def load_runs() -> tuple[dict[str, list[dict]], float, float]:
    """Per controller its runs by increasing N (success with interval, fixed ms), beta's success rate and today's ms per sample"""
    times = {(r["controller"], r["N"], r["n_euler"], r["n_anneal"]): r for r in _read(E6_TIMING_CSV)}
    runs = {c: [] for c in LABELS}
    for name, (labels, _) in RUNS.items():
        c = labels["controller"]
        if c not in runs or labels["n_euler"] not in (None, EULER_STEPS):
            continue
        t = times[c, labels["N"], labels["n_euler"], labels["n_anneal"]]
        runs[c].append({
            "N": labels["N"], "fixed_ms": t["policy_ms"] + t["other_ms"], "rollout_ms": t["rollout_ms"],
            **summarize(load_episodes(E6_DIR / f"{name}.csv")),
        })
    for c in runs:
        runs[c].sort(key=lambda r: r["N"])
    beta = summarize(load_episodes(E6_DIR / "beta.csv"))["success_rate"]
    slope = np.polyfit([r["N"] for r in runs["alpha"]], [r["rollout_ms"] for r in runs["alpha"]], 1)[0]
    return runs, beta, float(slope)


def max_cost(run: dict) -> float:
    """Largest cost per sample c (ms) with fixed_ms + c * N <= BUDGET_MS"""
    return (BUDGET_MS - run["fixed_ms"]) / run["N"]


def best_run(runs: list[dict], c: float) -> dict | None:
    """The run with the largest N that fits the budget at c ms per sample, None if none fits"""
    return next((r for r in reversed(runs) if c <= max_cost(r)), None)


def report(runs: dict[str, list[dict]], beta: float, today: float) -> None:
    """Table over the cost per sample and the largest cost with MIN_SUCCESS per controller; writes SAMPLE_COST_CSV"""
    limits = {}  # controller -> smallest run with MIN_SUCCESS
    for c, rs in runs.items():
        limits[c] = next((r for r in rs if r["success_rate"] >= MIN_SUCCESS), None)

    print(f"budget {BUDGET_MS:g} ms per control step; today's cost per sample {today:.5f} ms (slope of alpha's rollout time against N)")
    print(f"\n{'ms/sample':>9} {'x real time':>11}" + "".join(f" | {c + ': N':>9} {'success':>7} {'95% CI':>12}" for c in runs))
    rows = []
    for ms in (today, *ASSUMED_MS):
        speed = 1e3 * H * DT / ms  # simulated time over computing time of one rollout
        line = f"{ms:9.4f} {speed:11.0f}"
        for c, rs in runs.items():
            r, limit = best_run(rs, ms), limits[c]
            fits = {k: r[k] if r else None for k in ("N", "fixed_ms", "success_rate", "success_ci_low", "success_ci_high")}
            rows.append({
                "sample_ms": ms, "today": ms == today, "real_time_factor": speed, "controller": c, **fits,
                "step_ms": r["fixed_ms"] + ms * r["N"] if r else None,
                "min_N_90": limit["N"] if limit else None, "max_sample_ms_90": max_cost(limit) if limit else None,
            })
            N, p, ci = (str(r["N"]), f"{r['success_rate']:.1%}", f"{r['success_ci_low']:.1%}-{r['success_ci_high']:.1%}") if r else "---"
            line += f" | {N:>9} {p:>7} {ci:>12}"
        print(line)

    print(f"\nsmallest N with at least {MIN_SUCCESS:.0%} success, and the largest cost per sample at which it fits")
    for c, r in limits.items():
        if r is None:
            print(f"{c:<6} none")
            continue
        print(f"{c:<6} N = {r['N']:<4d} success {r['success_rate']:.1%} ({r['success_ci_low']:.1%}-{r['success_ci_high']:.1%}), "
              f"fixed {r['fixed_ms']:.2f} ms, up to {max_cost(r):.2f} ms per sample ({1e3 * H * DT / max_cost(r):.0f} x real time)")
    print(f"beta   success {beta:.1%} at any cost per sample\n")
    _write_rows([{**r, "sample_ms": f"{r['sample_ms']:.6g}"} for r in rows], SAMPLE_COST_CSV)


def plot(runs: dict[str, list[dict]], beta: float, today: float) -> None:
    """(a) the largest N that fits and (b) its success rate against the assumed cost per sample"""
    setup_style()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    fig, (ax_n, ax_s) = plt.subplots(1, 2, figsize=(2.6 * PANEL_SIZE, PANEL_SIZE), sharex=True, layout="constrained")
    top = max(ASSUMED_MS)
    for name, rs in runs.items():
        edges = sorted(e for r in rs if today < (e := max_cost(r)) < top)  # the curve only jumps where a run stops fitting
        c = np.array([today, *(x for e in edges for x in (e, np.nextafter(e, math.inf))), top])
        fits = [best_run(rs, x) for x in c]
        value = {k: [r[k] if r else math.nan for r in fits] for k in ("N", "success_rate", "success_ci_low", "success_ci_high")}
        style = {"color": COLORS[name], "label": LABELS[name], **CURVE_STYLE[name]}
        ax_n.plot(c, value["N"], **style)
        ax_s.plot(c, value["success_rate"], **style)
        ax_s.fill_between(c, value["success_ci_low"], value["success_ci_high"], color=COLORS[name], alpha=BAND_ALPHA, linewidth=0)
    ax_s.axhline(beta, color=PALETTE[3], linestyle=":", linewidth=1.2, label=BETA_LABEL, zorder=1)

    Ns = (*E6_NS, E6_LARGE_N)
    ax_n.set_yscale("log", base=2)
    ax_n.yaxis.set_major_locator(FixedLocator(Ns))
    ax_n.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:g}"))
    ax_n.yaxis.set_minor_locator(NullLocator())
    ax_n.set_ylabel("largest $N$ that fits")
    ax_n.set_title(f"(a) samples within {BUDGET_MS:g} ms")
    ax_s.set_ylim(-0.05, 1.05)
    ax_s.set_ylabel("success rate")
    ax_s.set_title("(b) success rate, 95% Wilson CI")
    ax_n.set_xscale("log")
    for ax in (ax_n, ax_s):
        ax.axvline(today, color=COLOR_LINE, linewidth=0.8, zorder=1)
        ax.xaxis.set_major_locator(FixedLocator((0.01, 0.1, 1, 10)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.set_xlabel("assumed cost per sample (ms)")
    ax_n.set_xlim(today / 1.4, top)
    ax_n.annotate("today", (today, 0.04), xycoords=("data", "axes fraction"), xytext=(4, 0), textcoords="offset points", fontsize=9)
    fig.legend(*ax_s.get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save_figure(fig, "e6_sample_cost", (".png", ".pdf"))


if __name__ == "__main__":
    data = load_runs()
    report(*data)
    plot(*data)
