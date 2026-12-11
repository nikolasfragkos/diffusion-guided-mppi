"""Experiment E1: success rate, cost and time per control step against the number of samples N"""

import argparse
import csv
import math
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for env, evaluate and controllers

from controllers import POLICY_FRACTION, make_alpha, make_gamma
from env import COLOR_REFERENCE, PALETTE, PANEL_SIZE, RESULTS_DIR, TUNE_SEEDS, make_scene, save_figure, setup_style
from evaluate import EVAL_DIR, SUMMARY_CSV, _mean_se, evaluate, save_run, summarize, test_scenes

E1_NS = (8, 16, 32, 64, 128, 256, 1024)
SPLIT_NS = (8, 32, 256)  # --split: sample budgets
SPLIT_FRACS = (0.25, 0.5, 0.75, 1.0)  # --split: candidate policy fractions for gamma
ALPHA_CSV = RESULTS_DIR / "e1_alpha.csv"
GAMMA_CSV = RESULTS_DIR / "e1_gamma.csv"
PAIRED_CSV = RESULTS_DIR / "e1_paired.csv"
SPLIT_CSV = RESULTS_DIR / "e1_split.csv"
ALPHA_LABEL = r"($\alpha$) Gaussian MPPI"
GAMMA_LABEL = r"($\gamma$) guided MPPI, 50% policy"
BETA_LABEL = r"($\beta$) policy alone"
EXPERT_LABEL = r"expert (2048 $\times$ 3)"


def _write_rows(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print(f"saved {path}")


def _run_series(name: str, make, path: Path) -> list[dict]:
    """Evaluate one controller on all test scenes for every N, save each run and one summary row per N to path"""
    scenes = test_scenes()
    rows = []
    for N in E1_NS:
        episodes = evaluate(partial(make, N=N), scenes, name, {"N": N})
        row = {"N": N, **save_run(episodes, f"{name}_N{N}")}
        w = [r["w_policy"] for r in episodes if r["w_policy"] is not None]
        if w:
            row["mean_w_policy"] = sum(w) / len(w)  # mean over episodes, as printed by evaluate.py
        rows.append(row)
    _write_rows(rows, path)
    return rows


def run_alpha() -> list[dict]:
    """Evaluate alpha on all test scenes for every N and write one summary row per N"""
    return _run_series("alpha", make_alpha, ALPHA_CSV)


def run_gamma() -> list[dict]:
    """Evaluate gamma (POLICY_FRACTION of the N samples from the policy) on all test scenes for every N"""
    return _run_series("gamma", make_gamma, GAMMA_CSV)


def _episodes(run: str) -> dict[int, dict] | None:
    """Per-episode rows of results/eval/<run>.csv by scene seed, None if the run is missing"""
    path = EVAL_DIR / f"{run}.csv"
    if not path.exists():
        return None
    with path.open(newline="") as f:
        return {int(r["scene_seed"]): r for r in csv.DictReader(f)}


def _paired_diff(a: dict[int, dict], b: dict[int, dict]) -> tuple[int, float, float, float]:
    """Over the scenes both a and b solve: count, mean cost difference a - b, its SE, share where a is cheaper"""
    both = [s for s in a if s in b and a[s]["outcome"] == b[s]["outcome"] == "success"]
    d = [float(a[s]["cost"]) - float(b[s]["cost"]) for s in both]
    mean, se = _mean_se(d)
    return len(both), mean, se, (sum(x < 0 for x in d) / len(d) if d else math.nan)


def paired() -> list[dict]:
    """Per N, paired cost differences gamma - alpha, gamma - expert and alpha - expert on scenes both solve"""
    expert = _episodes("expert")
    pairs = (("gamma", "alpha"), ("gamma", "expert"), ("alpha", "expert"))
    rows = []
    for N in E1_NS:
        runs = {"alpha": _episodes(f"alpha_N{N}"), "gamma": _episodes(f"gamma_N{N}"), "expert": expert}
        if any(v is None for v in runs.values()):
            continue
        row = {"N": N}
        for a, b in pairs:
            n, mean, se, cheaper = _paired_diff(runs[a], runs[b])
            key = f"{a[0]}{b[0]}"  # ga, ge, ae
            row.update({f"n_{key}": n, f"diff_{key}": mean, f"se_{key}": se, f"cheaper_{key}": cheaper})
        rows.append(row)
    if not rows:
        print("paired: no N with alpha, gamma and expert runs")
        return rows

    print("\npaired cost differences on the test scenes both controllers solve: mean +- SE, share where the first is cheaper")
    head = "".join(f" {f'{a} - {b}':>29}" for a, b in pairs)
    print(f"{'N':>5}{head}")
    for r in rows:
        line = f"{r['N']:5d}"
        for a, b in pairs:
            k = f"{a[0]}{b[0]}"
            line += f" {r[f'n_{k}']:3d} {r[f'diff_{k}']:+8.1f} +- {r[f'se_{k}']:4.1f} {r[f'cheaper_{k}']:6.1%}"
        print(line)
    _write_rows(rows, PAIRED_CSV)
    return rows


def _step_mean(episodes: list[dict], key: str) -> float:
    """Mean of a per-episode column over all control steps (episodes weighted by length), nan if the column is empty"""
    rows = [r for r in episodes if r[key] is not None]
    steps = sum(r["steps"] for r in rows)
    return sum(r[key] * r["steps"] for r in rows) / steps if steps else math.nan


def run_split() -> None:
    """Alpha and gamma with every SPLIT_FRACS on the tuning scenes for every SPLIT_NS; pick the fraction, write SPLIT_CSV"""
    scenes = [make_scene(s) for s in TUNE_SEEDS]  # tuning scenes only, never the test set
    rows, by_frac = [], {f: [] for f in SPLIT_FRACS}
    for N in SPLIT_NS:
        runs = [("alpha", 0.0, partial(make_alpha, N=N))]
        runs += [("gamma", f, partial(make_gamma, N=N, frac=f)) for f in SPLIT_FRACS]
        for name, frac, make in runs:
            episodes = evaluate(make, scenes, name, {"N": N, "frac": frac})  # not saved to results/eval/
            s = summarize(episodes)
            rows.append({
                "N": N, "controller": name, "frac": frac, "n_policy": round(frac * N), "n": s["n"],
                "successes": sum(r["outcome"] == "success" for r in episodes),
                "collisions": sum(r["outcome"] == "collision" for r in episodes),
                "mean_cost_success": s["mean_cost_success"], "se_cost_success": s["se_cost_success"],
                "mean_ess": s["mean_ess"], "mean_w_policy": _step_mean(episodes, "w_policy"),
                "ms_per_step": s["ms_per_step"],
            })
            if name == "gamma":
                by_frac[frac] += episodes

    print(f"\nsplit check, {len(scenes)} tuning scenes (seeds {TUNE_SEEDS.start}-{TUNE_SEEDS.stop - 1})")
    print(f"{'N':>4} {'ctrl':>6} {'frac':>5} {'K':>4} {'success':>8} {'coll':>5} {'cost':>17} {'ESS':>7} {'w_policy':>8} {'ms':>6}")
    for r in rows:
        w = "-" if math.isnan(r["mean_w_policy"]) else f"{r['mean_w_policy']:.3f}"
        print(
            f"{r['N']:4d} {r['controller']:>6} {r['frac']:5.2f} {r['n_policy']:4d} {r['successes']:4d}/{r['n']:<3d} "
            f"{r['collisions']:5d} {r['mean_cost_success']:8.1f} +- {r['se_cost_success']:5.1f} "
            f"{r['mean_ess']:7.1f} {w:>8} {r['ms_per_step']:6.2f}"
        )

    # Choice: most successes summed over SPLIT_NS; a tie goes to the lowest mean cost of those successes
    print(f"\ngamma per fraction, summed over N = {list(SPLIT_NS)}")
    score = {}
    for f, episodes in by_frac.items():
        ok = [r["cost"] for r in episodes if r["outcome"] == "success"]
        cost = sum(ok) / len(ok) if ok else math.inf
        score[f] = (-len(ok), cost)
        print(f"  frac {f:4.2f}: {len(ok):3d} of {len(episodes)} successes, mean cost {cost:8.1f}")
    best = min(SPLIT_FRACS, key=lambda f: score[f])
    agree = "agree" if best == POLICY_FRACTION else "disagree"
    print(f"chosen fraction {best} vs POLICY_FRACTION = {POLICY_FRACTION}: {agree}")

    with SPLIT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print(f"saved {SPLIT_CSV}")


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


def load_summary_row(run: str) -> dict | None:
    """The row of run in the evaluation summary, or None if it has not been evaluated"""
    if not SUMMARY_CSV.exists():
        return None
    return next((r for r in load_rows(SUMMARY_CSV) if r["run"] == run), None)


def load_expert() -> dict | None:
    """The "expert" row of the evaluation summary, or None if the expert has not been evaluated"""
    return load_summary_row("expert")


def print_table(series: list[tuple[str, list[dict], str]]) -> None:
    """One table per series; w_policy only for series that have it"""
    for label, rows, _ in series:
        has_w = "mean_w_policy" in rows[0]
        print(f"\n{label}, {rows[0]['n']} test scenes")
        print(
            f"{'N':>5} {'success':>8} {'collision':>9} {'timeout':>8} {'cost':>16} {'steps':>12} {'ESS':>7} {'ESS/N':>6} "
            f"{'ms':>6}" + (f" {'w_policy':>8}" if has_w else "")
        )
        for r in rows:
            print(
                f"{r['N']:5d} {r['success_rate']:8.1%} {r['collision_rate']:9.1%} {r['timeout_rate']:8.1%} "
                f"{r['mean_cost_success']:8.1f} +- {r['se_cost_success']:4.1f} "
                f"{r['mean_steps_success']:5.1f} +- {r['se_steps_success']:3.1f} "
                f"{r['mean_ess']:7.1f} {r['mean_ess'] / r['N']:6.3f} {r['ms_per_step']:6.2f}"
                + (f" {r['mean_w_policy']:8.3f}" if has_w else "")
            )


def plot(series: list[tuple[str, list[dict], str]], expert: dict | None = None, beta: dict | None = None) -> None:
    """Success rate, cost of successes and time per step against N, one line per (label, rows, color) entry

    The expert is a dashed line in every panel, beta (no N) a dotted line in the success and time panels
    """
    setup_style()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FormatStrFormatter, LogLocator, NullFormatter, NullLocator

    fig, (ax_s, ax_c, ax_t) = plt.subplots(
        1, 3, figsize=(3 * PANEL_SIZE, PANEL_SIZE * 0.9), sharex=True, layout="constrained"
    )
    for label, rows, color in series:
        style = {"color": color, "marker": "o", "markersize": 4, "linewidth": 1.2, "capsize": 2.5, "label": label}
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
    if beta is not None:
        ref = {"color": PALETTE[3], "linestyle": ":", "linewidth": 1.2, "zorder": 1}
        ax_s.axhline(beta["success_rate"], label=BETA_LABEL, **ref)
        ax_t.axhline(beta["ms_per_step"], **ref)

    ax_s.set_ylim(-0.05, 1.05)
    ax_s.set_ylabel("success rate")
    ax_s.set_title("(a) success rate, 95% Wilson CI")
    fig.legend(*ax_s.get_legend_handles_labels(), loc="outside lower center", ncols=4)  # every entry is in panel (a)
    ax_c.set_ylabel("cost of successful episodes")
    ax_c.set_title("(b) mean cost $\\pm$ SE")
    ax_t.set_yscale("log")
    ax_t.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax_t.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax_t.yaxis.set_minor_formatter(NullFormatter())
    ax_t.set_ylabel("ms per control step")
    ax_t.set_title("(c) time per control step")

    all_N = sorted({r["N"] for _, rows, _ in series for r in rows})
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
    parser.add_argument("--split", action="store_true", help="policy fraction of gamma on the tuning scenes, results/e1_split.csv")
    parser.add_argument(
        "--controllers", nargs="+", choices=("alpha", "gamma"), default=["alpha", "gamma"],
        help="controllers to run (default both); the others are loaded from their e1_*.csv",
    )
    args = parser.parse_args()
    if args.split:
        run_split()
        raise SystemExit

    run = set() if args.plot_only else set(args.controllers)
    series = []
    for name, runner, path, label, color in (
        ("alpha", run_alpha, ALPHA_CSV, ALPHA_LABEL, PALETTE[0]),
        ("gamma", run_gamma, GAMMA_CSV, GAMMA_LABEL, PALETTE[2]),
    ):
        if name in run:
            series.append((label, runner(), color))
        elif path.exists():
            series.append((label, load_rows(path), color))
        else:
            print(f"{path} not found, {name} skipped (run with --controllers {name})")
    if not series:
        raise SystemExit("nothing to plot")
    print_table(series)
    paired()
    expert = load_expert()
    if expert is not None:
        print(
            f"\nexpert: success {expert['success_rate']:.1%}, cost {expert['mean_cost_success']:.1f} +- "
            f"{expert['se_cost_success']:.1f}, steps {expert['mean_steps_success']:.1f}, "
            f"ESS {expert['mean_ess']:.1f}, {expert['ms_per_step']:.2f} ms"
        )
    plot(series, expert, load_summary_row("beta"))
