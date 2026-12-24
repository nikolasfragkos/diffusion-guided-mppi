"""Experiment E5: annealed MPPI without (delta) and with the policy (epsilon) against alpha and gamma"""

import argparse
import csv
import math
import sys
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for env, evaluate and controllers

from collect_data import passing_side
from controllers import BETA1, BETA2, make_alpha, make_dial, make_dial_gamma
from e1_samples import ALPHA_LABEL, GAMMA_CSV, PAIRED_CSV, _paired_diff, _write_rows
from e2_ood import CONDITIONS, E2_N, episode_csv, load_episodes, write_episodes
from e3_modes import E3_CSV, E3_N, e3_scenes
from e4_timing import E4_CSV, E4_EULER_CSV
from env import (
    COLOR_SAMPLE,
    PALETTE,
    PANEL_SIZE,
    RESULTS_DIR,
    TEST_SEEDS,
    TUNE_SEEDS,
    make_scene,
    run_episode,
    save_figure,
    setup_style,
)
from evaluate import EVAL_DIR, episode_cost, evaluate, outcome, replay, summarize
from flow_policy import EULER_STEPS

E5_TUNE_N = 64  # rollouts per control step
E5_ANNEALS = (2, 4)
E5_BETAS = (0.5, 1.0, 2.0, math.inf)  # candidates for beta1 and beta2, math.inf = no decay
E5_TUNE_CSV = RESULTS_DIR / "e5_tune.csv"
NO_DECAY = (math.inf, math.inf)

E5_NS = (16, 64, 256)  # rollouts per control step
E5_LARGE_NS = (1024, 4096)  # delta only, with E5_LARGE_ANNEAL iterations
E5_LARGE_ANNEAL = 4
E5_CONDITIONS = ("rotated", "many")  # of E2, at N = E2_N
E5_DIR = RESULTS_DIR / "e5"  # per-episode CSVs, <run>.csv
E5_CSV = RESULTS_DIR / "e5_dial.csv"
MAKERS = {  # run name prefix -> (controller column, factory)
    "dial": ("dial", make_dial),
    "dialgamma": ("dial_gamma", make_dial_gamma),
    "iter": ("iter", partial(make_dial, beta1=math.inf, beta2=math.inf)),  # iterations without decay
}
RUNS = {  # run name -> (condition, prefix, N, n_anneal)
    **{f"{p}_N{N}_I{i}": ("nominal", p, N, i) for N in E5_NS for i in E5_ANNEALS for p in MAKERS},
    **{f"dial_N{N}_I{E5_LARGE_ANNEAL}": ("nominal", "dial", N, E5_LARGE_ANNEAL) for N in E5_LARGE_NS},
    **{f"{c}_{p}_N{E2_N}_I{i}": (c, p, E2_N, i) for c in E5_CONDITIONS for i in E5_ANNEALS for p in ("dial", "dialgamma")},
}
COLORS = {"alpha": PALETTE[0], "gamma": PALETTE[2], "dial": PALETTE[1], "dial_gamma": PALETTE[3], "iter": COLOR_SAMPLE}
E5_REPLAY_DIR = E5_DIR / "replay"
STALL_SEED = 10032  # --gifs: rotated, gamma times out near the goal
NOMINAL_SEED = 10000  # --gifs: the test scene of the other replays
GIF_ANNEAL = 2
E5_MODES_CSV = RESULTS_DIR / "e5_modes.csv"
MODES_ANNEAL = 2  # --modes
MODES_REFERENCES = ("alpha_lam1", "gamma_lam1")  # --modes: rows of E3_CSV
PLOT_ANNEAL = 2  # n_anneal in panels (a) and (c)
PLOT_TIME_NS = (64, 256, 1024, 4096)  # panel (b), N = 16 costs far more and is left out
PLOT_CONDITIONS = ("nominal", "many", "rotated")


def _by_seed(rows: list[dict]) -> dict[int, dict]:
    return {r["scene_seed"]: r for r in rows}


def _merge(runs: list[dict[int, dict]]) -> dict[int, dict]:
    """One entry per scene over several runs: the mean cost, a success only if every run solves the scene"""
    return {
        s: {
            "outcome": "success" if all(r[s]["outcome"] == "success" for r in runs) else "failure",
            "cost": sum(r[s]["cost"] for r in runs) / len(runs),
        }
        for s in runs[0]
    }


def _row(controller: str, n_anneal: int | None, beta1: float | None, beta2: float | None, rows: list[dict]) -> dict:
    s = summarize(rows)
    return {
        "controller": controller, "N": E5_TUNE_N, "n_anneal": n_anneal, "beta1": beta1, "beta2": beta2, "n": s["n"],
        "successes": sum(r["outcome"] == "success" for r in rows),
        "mean_cost_success": s["mean_cost_success"], "se_cost_success": s["se_cost_success"],
        "n_paired": None, "diff_alpha": None, "se_alpha": None, "cheaper_alpha": None, "mean_ess": s["mean_ess"],
    }


def tune() -> None:
    """Delta with every pair (beta1, beta2) against alpha on the tuning scenes; prints the choice, writes E5_TUNE_CSV"""
    scenes = [make_scene(s) for s in TUNE_SEEDS]  # tuning scenes only, never the test set
    pairs = [(b1, b2) for b1 in E5_BETAS for b2 in E5_BETAS]
    alpha_rows = evaluate(partial(make_alpha, N=E5_TUNE_N), scenes, "alpha", {"N": E5_TUNE_N})
    alpha = _by_seed(alpha_rows)
    table = [_row("alpha", None, None, None, alpha_rows)]
    runs = {}  # (n_anneal, beta1, beta2) -> episodes

    a = table[0]
    for n_anneal in E5_ANNEALS:
        print(f"\ndelta, N = {E5_TUNE_N}, n_anneal = {n_anneal}, {len(scenes)} tuning scenes; paired: cost minus alpha's")
        print(f"{'beta1':>6} {'beta2':>6} {'success':>8} {'cost':>17} {'paired - alpha':>16} {'cheaper':>7} {'ESS':>6}")
        print(
            f"{'alpha':>13} {a['successes']:>5}/{a['n']} {a['mean_cost_success']:8.1f} +- {a['se_cost_success']:5.1f} "
            f"{'-':>16} {'-':>7} {a['mean_ess']:6.1f}"
        )
        for b1, b2 in pairs:
            rows = evaluate(partial(make_dial, N=E5_TUNE_N, n_anneal=n_anneal, beta1=b1, beta2=b2), scenes, "dial", {})
            runs[n_anneal, b1, b2] = rows
            r = _row("dial", n_anneal, b1, b2, rows)
            r.update(zip(("n_paired", "diff_alpha", "se_alpha", "cheaper_alpha"), _paired_diff(_by_seed(rows), alpha)))
            table.append(r)
            diff_text = f"{r['diff_alpha']:+.1f} +- {r['se_alpha']:.1f}"
            print(
                f"{b1:>6g} {b2:>6g} {r['successes']:>5}/{r['n']} {r['mean_cost_success']:8.1f} +- {r['se_cost_success']:5.1f} "
                f"{diff_text:>16} {r['cheaper_alpha']:7.0%} {r['mean_ess']:6.1f}",
                flush=True,
            )

    # One pair for every n_anneal: most successes, then the lowest mean cost of the pooled successes
    pooled = {p: summarize([r for i in E5_ANNEALS for r in runs[(i, *p)]]) for p in pairs}
    merged = {p: _merge([_by_seed(runs[(i, *p)]) for i in E5_ANNEALS]) for p in pairs}
    ranking = sorted(pairs, key=lambda p: (-pooled[p]["success_rate"], pooled[p]["mean_cost_success"]))
    choice = ranking[0]
    default = (BETA1, BETA2)

    def text(p: tuple[float, float]) -> str:
        s = pooled[p]
        return f"({p[0]:g}, {p[1]:g}), {round(s['success_rate'] * s['n'])}/{s['n']}, mean cost {s['mean_cost_success']:.1f}"

    print(f"\nchoice over n_anneal = {E5_ANNEALS}: (beta1, beta2) = {text(choice)}")
    print(f"make_dial's defaults:          (beta1, beta2) = {text(default)}, rank {ranking.index(default) + 1} of {len(pairs)}")
    n, diff, se, _ = _paired_diff(merged[choice], merged[default])
    if choice != default:
        print(f"choice - defaults, paired on {n} scenes (cost averaged over n_anneal): {diff:+.1f} +- {se:.1f}")

    best_finite = next(p for p in ranking if math.isfinite(p[0]) and math.isfinite(p[1]))
    for p in dict.fromkeys((choice, best_finite)):
        if p == NO_DECAY:
            continue
        n, diff, se, _ = _paired_diff(merged[p], merged[NO_DECAY])
        verdict = "within one SE of each other" if abs(diff) <= se else "more than one SE apart"
        print(f"({p[0]:g}, {p[1]:g}) - (inf, inf), paired on {n} scenes: {diff:+.1f} +- {se:.1f}, {verdict}")
    print()
    _write_rows(table, E5_TUNE_CSV)


def run(name: str) -> None:
    """Evaluate one of RUNS on the test seeds under its condition, fresh controller per scene seeded by the scene seed"""
    condition, prefix, N, n_anneal = RUNS[name]
    controller, make = MAKERS[prefix]
    make_cond = make_scene if condition == "nominal" else CONDITIONS[condition]
    scenes = [make_cond(s) for s in TEST_SEEDS]
    params = {"N": N, "n_anneal": n_anneal}
    write_episodes(evaluate(partial(make, **params), scenes, controller, params), E5_DIR / f"{name}.csv")


def reference_csv(condition: str, controller: str, N: int) -> Path:
    """Per-episode CSV of alpha or gamma, from E1 and evaluate.py or from E2"""
    return EVAL_DIR / f"{controller}_N{N}.csv" if condition == "nominal" else episode_csv(condition, controller)


def report() -> None:
    """One row per run and per alpha and gamma reference, with paired differences at the same N; writes E5_CSV"""
    groups: dict[tuple[str, int], list[str]] = {}
    for name, (condition, _, N, _) in RUNS.items():
        if (E5_DIR / f"{name}.csv").exists():
            groups.setdefault((condition, N), []).append(name)
        else:
            print(f"{E5_DIR / name}.csv not found, skipped")

    table = []
    for (condition, N), names in groups.items():
        references = ("alpha",) if N in E5_LARGE_NS else ("alpha", "gamma")
        episodes = {c: load_episodes(reference_csv(condition, c, N)) for c in references}
        by_seed = {c: _by_seed(rows) for c, rows in episodes.items()}
        entries = [(c, None, rows) for c, rows in episodes.items()]
        entries += [(MAKERS[RUNS[n][1]][0], RUNS[n][3], load_episodes(E5_DIR / f"{n}.csv")) for n in names]

        print(f"\n=== {condition}, N = {N}, {len(TEST_SEEDS)} test seeds; paired: cost minus the reference's, on the scenes both solve")
        print(
            f"{'controller':<10} {'I':>2} {'success':>7} {'95% CI':>13} {'coll':>4} {'tout':>4} {'cost':>16} {'ESS':>6} "
            f"{'w_policy':>8} {'- alpha':>16} {'- gamma':>16}"
        )
        for controller, n_anneal, rows in entries:
            w = [r["w_policy"] for r in rows if r["w_policy"] is not None]
            row = {
                "condition": condition, "controller": controller, "N": N, "n_anneal": n_anneal, **summarize(rows),
                "mean_w_policy": sum(w) / len(w) if w else None,
            }
            texts = {}
            for c in ("alpha", "gamma"):
                stats = (None,) * 4
                if c in references and controller not in ("alpha", c):  # gamma keeps its difference to alpha
                    stats = _paired_diff(_by_seed(rows), by_seed[c])
                row.update(zip((f"n_{c}", f"diff_{c}", f"se_{c}", f"cheaper_{c}"), stats))
                texts[c] = "-" if stats[1] is None else f"{stats[1]:+.1f} +- {stats[2]:.1f}"
            table.append(row)
            w_text = "-" if row["mean_w_policy"] is None else f"{row['mean_w_policy']:.3f}"
            print(
                f"{controller:<10} {n_anneal or '-':>2} {row['success_rate']:7.1%} "
                f"{row['success_ci_low']:6.1%}-{row['success_ci_high']:6.1%} {round(row['collision_rate'] * row['n']):4d} "
                f"{round(row['timeout_rate'] * row['n']):4d} {row['mean_cost_success']:8.1f} +- {row['se_cost_success']:4.1f} "
                f"{row['mean_ess']:6.1f} {w_text:>8} {texts['alpha']:>16} {texts['gamma']:>16}"
            )
    if table:
        print()
        _write_rows(table, E5_CSV)


def _read(path: Path) -> list[dict]:
    """Rows of a result CSV: numbers as float, empty cells as None"""
    def value(text: str):
        try:
            return float(text) if text else None
        except ValueError:
            return text

    with path.open(newline="") as f:
        return [{k: value(v) for k, v in row.items()} for row in csv.DictReader(f)]


def plot() -> None:
    """(a) paired cost difference to alpha against N, (b) cost against time per step, (c) success rate per condition"""
    setup_style()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator, PercentFormatter

    runs = {(r["condition"], r["controller"], r["N"], r["n_anneal"]): r for r in _read(E5_CSV)}
    time_ms = {(r["controller"], r["N"], r["n_euler"], r["n_anneal"]): r["median_ms"] for r in _read(E4_CSV)}
    paired = {r["N"]: r for r in _read(PAIRED_CSV)}  # gamma - alpha
    few_euler = {(r["controller"], r["N"], r["n_euler"]): r for r in _read(E4_EULER_CSV)}
    gamma_e1 = {r["N"]: r for r in _read(GAMMA_CSV)}  # for N = 1024, which E5 does not run

    fig, (ax_d, ax_t, ax_s) = plt.subplots(1, 3, figsize=(3.8 * PANEL_SIZE, 1.2 * PANEL_SIZE), width_ratios=(1, 1.5, 1), layout="constrained")

    # (a)
    ax_d.axhline(0.0, color=COLORS["alpha"], linewidth=1.2, zorder=1)
    ax_d.text(0.97, 6, r"$\alpha$", transform=ax_d.get_yaxis_transform(), color=COLORS["alpha"], ha="right", va="bottom")
    ax_d.text(0.97, 0.04, r"below 0: cheaper than $\alpha$", transform=ax_d.transAxes, fontsize=9, ha="right")
    series = ("gamma", "dial", "iter", "dial_gamma")
    for k, c in enumerate(series):
        if c == "gamma":
            data = [(i, paired[N]["diff_ga"], paired[N]["se_ga"]) for i, N in enumerate(E5_NS) if N in paired]
        else:
            data = [(i, runs[key]["diff_alpha"], runs[key]["se_alpha"]) for i, N in enumerate(E5_NS) if (key := ("nominal", c, N, PLOT_ANNEAL)) in runs]
        x = [i + (k - (len(series) - 1) / 2) * 0.17 for i, _, _ in data]
        ax_d.errorbar(x, [d for _, d, _ in data], yerr=[e for _, _, e in data], color=COLORS[c], marker="o", markersize=4, linestyle="none", capsize=2.5)
    ax_d.set_xticks(range(len(E5_NS)), [str(N) for N in E5_NS])
    ax_d.set_xlabel("rollouts per control step $N$")
    ax_d.set_ylabel(r"cost $-$ cost $\alpha$ (paired)")
    ax_d.set_title(r"(a) paired cost difference $\pm$ SE")

    # (b)
    n_dial = E5_LARGE_ANNEAL
    curves = (  # label, points (N, median ms, row), style, label offsets in pt other than (4, 5)
        (ALPHA_LABEL, [(N, time_ms.get(("alpha", N, None, None)), runs.get(("nominal", "alpha", N, None))) for N in PLOT_TIME_NS],
         {"color": COLORS["alpha"], "marker": "o"}, {1024: (4, 7)}),
        (r"($\gamma$) guided MPPI", [(N, time_ms.get(("gamma", N, EULER_STEPS, None)), gamma_e1.get(N)) for N in PLOT_TIME_NS],
         {"color": COLORS["gamma"], "marker": "o"}, {256: (-6, -1)}),
        (r"($\gamma$), 5 Euler steps", [(N, time_ms.get(("gamma", N, 5, None)), few_euler.get(("gamma", N, 5))) for N in PLOT_TIME_NS],
         {"color": COLORS["gamma"], "marker": "D", "markerfacecolor": "white", "linestyle": "--"}, {64: (-5, -3), 256: (-5, -4)}),
        (rf"($\delta$) annealed, $I$ = {n_dial}", [(N, time_ms.get(("dial", N, None, n_dial)), runs.get(("nominal", "dial", N, n_dial))) for N in (256, *E5_LARGE_NS)],
         {"color": COLORS["dial"], "marker": "s", "markerfacecolor": "white"}, {256: (0, -17), 1024: (5, 3), 4096: (-5, -4)}),
    )
    for label, points, style, offsets in curves:
        points = [(N, t, r) for N, t, r in points if t is not None and r is not None]
        ax_t.errorbar(
            [t for _, t, _ in points], [r["mean_cost_success"] for _, _, r in points], yerr=[r["se_cost_success"] for _, _, r in points],
            markersize=4.5, linewidth=1.2, elinewidth=0.7, capsize=2, label=label, zorder=3, **style,
        )
        for N, t, r in points:
            offset = offsets.get(N, (4, 5))
            ax_t.annotate(
                str(N), (t, r["mean_cost_success"]), xytext=offset, textcoords="offset points", fontsize=8, zorder=2,
                color=style["color"],
                ha="center" if offset[0] == 0 else "left" if offset[0] > 0 else "right", va="bottom" if offset[1] > 0 else "top",
            )
    ax_t.set_xscale("log")
    ax_t.set_xlim(0.7, 45)
    ax_t.xaxis.set_major_locator(FixedLocator((1, 2, 5, 10, 20)))
    ax_t.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax_t.xaxis.set_minor_locator(NullLocator())
    ax_t.set_xlabel("median ms per control step")
    ax_t.set_ylabel("cost of successful episodes")
    ax_t.set_title(r"(b) mean cost $\pm$ SE, labels: $N$")

    # (c)
    series = ("alpha", "gamma", "dial", "dial_gamma")
    for k, c in enumerate(series):
        n_anneal = None if c in ("alpha", "gamma") else PLOT_ANNEAL
        data = [(i, runs[key]) for i, cond in enumerate(PLOT_CONDITIONS) if (key := (cond, c, E2_N, n_anneal)) in runs]
        p = [r["success_rate"] for _, r in data]
        err = [[r["success_rate"] - r["success_ci_low"] for _, r in data], [r["success_ci_high"] - r["success_rate"] for _, r in data]]
        x = [i + (k - (len(series) - 1) / 2) * 0.17 for i, _ in data]
        ax_s.errorbar(x, p, yerr=err, color=COLORS[c], marker="o", markersize=4, linestyle="none", capsize=2.5)
    ax_s.set_ylim(0.9, 1.005)
    ax_s.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_s.set_xticks(range(len(PLOT_CONDITIONS)), PLOT_CONDITIONS)
    ax_s.set_ylabel("success rate (axis from 90%)")
    ax_s.set_title(f"(c) success rate, 95% Wilson CI ($N$ = {E2_N})")

    for ax, n in ((ax_d, len(E5_NS)), (ax_s, len(PLOT_CONDITIONS))):
        ax.set_xlim(-0.5, n - 0.5)
        ax.tick_params(axis="x", which="both", length=0)
    handles, labels = ax_t.get_legend_handles_labels()
    for c, label in (
        ("dial", rf"($\delta$) annealed, $I$ = {PLOT_ANNEAL}"),
        ("dial_gamma", rf"($\epsilon$) annealed + policy, $I$ = {PLOT_ANNEAL}"),
        ("iter", rf"constant noise, $I$ = {PLOT_ANNEAL}"),
    ):
        handles.append(ax_d.errorbar([], [], yerr=[], color=COLORS[c], marker="o", markersize=4, linestyle="none", capsize=2.5))
        labels.append(label)
    fig.legend(handles, labels, loc="outside lower center", ncols=4)
    save_figure(fig, "e5_dial", (".png", ".pdf"))


def gifs() -> None:
    """Replays of delta and epsilon on the rotated scene where gamma stalls and on a normal test scene"""
    jobs = [(f"rotated_{p}", p, STALL_SEED, CONDITIONS["rotated"](STALL_SEED)) for p in ("dialgamma", "dial")]
    jobs += [(f"{p}_N{E2_N}_I{GIF_ANNEAL}", p, NOMINAL_SEED, make_scene(NOMINAL_SEED)) for p in ("dial", "dialgamma")]
    lines = []
    for name, prefix, seed, scene in jobs:
        print(f"\n=== {name}, seed {seed}")
        r = replay(partial(MAKERS[prefix][1], N=E2_N, n_anneal=GIF_ANNEAL), seed, name, scene=scene, out_dir=E5_REPLAY_DIR)
        distance = np.linalg.norm(r["trajectory"][:, :2] - scene.goal, axis=1)
        lines.append(f"{name:<18} seed {seed}: {outcome(r):<9} {r['steps']:3d} steps, smallest distance to the goal {distance.min():.3f} m")
    print("\n" + "\n".join(lines))


def modes() -> None:
    """Delta and epsilon on the near-symmetric scenes of E3, next to alpha and gamma from E3_CSV; writes E5_MODES_CSV"""
    keys = ("n", "success_rate", "success_ci_low", "success_ci_high", "left_share", "mean_cost_success", "se_cost_success", "mean_steps_success")
    e3 = {r["run"]: r for r in _read(E3_CSV)}
    table = [{"run": name, "N": int(e3[name]["N"]), "n_anneal": None, **{k: e3[name][k] for k in keys}} for name in MODES_REFERENCES]
    for prefix in ("dial", "dialgamma"):
        rows, left = [], 0
        for _, scene in e3_scenes():
            c = MAKERS[prefix][1](N=E3_N, n_anneal=MODES_ANNEAL, seed=scene.seed)
            r = run_episode(c, scene)
            rows.append({"outcome": outcome(r), "steps": r["steps"], "cost": episode_cost(r, scene), "mean_ess": r["mean_ess"], "ms_per_step": r["ms_per_step"]})
            left += passing_side(r["trajectory"], scene) > 0
        s = {**summarize(rows), "left_share": left / len(rows)}
        table.append({"run": f"{prefix}_I{MODES_ANNEAL}", "N": E3_N, "n_anneal": MODES_ANNEAL, **{k: s[k] for k in keys}})

    print(f"E3 scenes, N = {E3_N}, lambda = 1")
    print(f"{'run':<13} {'n':>4} {'success':>7} {'95% CI':>13} {'left':>6} {'cost':>16} {'steps':>6}")
    for r in table:
        print(
            f"{r['run']:<13} {r['n']:4.0f} {r['success_rate']:7.1%} {r['success_ci_low']:6.1%}-{r['success_ci_high']:6.1%} "
            f"{r['left_share']:6.1%} {r['mean_cost_success']:8.1f} +- {r['se_cost_success']:4.1f} {r['mean_steps_success']:6.1f}"
        )
    _write_rows([{**r, "n": int(r["n"])} for r in table], E5_MODES_CSV)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E5: annealed MPPI")
    parser.add_argument("--tune", action="store_true", help="beta1 and beta2 on the tuning scenes, results/e5_tune.csv")
    parser.add_argument("--only", nargs="+", choices=list(RUNS), default=list(RUNS), metavar="RUN", help=f"runs to evaluate (default all): {', '.join(RUNS)}")
    parser.add_argument("--gifs", action="store_true", help="replays of dial and dial_gamma, results/e5/replay/")
    parser.add_argument("--modes", action="store_true", help="dial and dial_gamma on the scenes of E3, results/e5_modes.csv")
    parser.add_argument("--plot-only", action="store_true", help="skip the runs, report and figure from the CSV files")
    args = parser.parse_args()
    if args.tune:
        tune()
    elif args.gifs:
        gifs()
    elif args.modes:
        modes()
    else:
        if not args.plot_only:
            for run_name in args.only:
                run(run_name)
        report()
        plot()
