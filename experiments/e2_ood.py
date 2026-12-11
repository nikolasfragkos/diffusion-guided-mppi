"""Experiment E2: alpha, gamma, beta and the expert under distribution shift of the scenes"""

import argparse
import csv
import math
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for env, evaluate and controllers

from controllers import POLICY_FRACTION, make_alpha, make_beta, make_expert, make_gamma
from e1_samples import ALPHA_LABEL, BETA_LABEL, EXPERT_LABEL, GAMMA_LABEL, _paired_diff
from env import COLOR_REFERENCE, OOD_CONDITIONS, PALETTE, PANEL_SIZE, RESULTS_DIR, TEST_SEEDS, save_figure, setup_style
from evaluate import EVAL_DIR, _fmt, evaluate, print_collisions, replay, summarize

E2_N = 64  # samples per update of alpha and gamma
CONDITIONS = {name: make for name, make in OOD_CONDITIONS.items() if name != "nominal"}  # many, large, rotated
E2_DIR = RESULTS_DIR / "e2"  # per-episode CSVs, <condition>_<controller>.csv
E2_CSV = RESULTS_DIR / "e2_ood.csv"
E2_REPLAY_DIR = E2_DIR / "replay"
NEAR_GOAL = 0.6  # m, --gifs: "stays near the goal" radius for the timeout analysis
TAIL = 50  # --gifs: last steps of the timeout analysed
CONTROLLERS = {  # name -> (factory, parameters, nominal run in results/eval/)
    "alpha": (partial(make_alpha, N=E2_N), {"N": E2_N}, f"alpha_N{E2_N}"),
    "gamma": (partial(make_gamma, N=E2_N), {"N": E2_N}, f"gamma_N{E2_N}"),
    "beta": (make_beta, {}, "beta"),
    "expert": (make_expert, {}, "expert"),
}
PLOT_STYLE = {  # controller -> (legend label, bar style), colors as in results/e1_samples.png
    "alpha": (ALPHA_LABEL, {"color": PALETTE[0]}),
    "beta": (BETA_LABEL, {"color": PALETTE[3]}),
    "gamma": (GAMMA_LABEL, {"color": PALETTE[2]}),
    "expert": (EXPERT_LABEL, {"facecolor": "white", "edgecolor": COLOR_REFERENCE, "linewidth": 0.8}),
}
BAR_GROUP = 0.8  # width of one condition's group of bars, in x units
INT_COLUMNS = ("N", "scene_seed", "steps")
FLOAT_COLUMNS = ("cost", "mean_ess", "w_policy", "ms_per_step")


def episode_csv(condition: str, controller: str) -> Path:
    """Per-episode CSV of one condition and controller; nominal is the test-set run in results/eval/"""
    if condition == "nominal":
        return EVAL_DIR / f"{CONTROLLERS[controller][2]}.csv"
    return E2_DIR / f"{condition}_{controller}.csv"


def load_episodes(path: Path) -> list[dict]:
    """Per-episode rows with numbers parsed; empty cells and columns missing in older CSVs become None"""
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in INT_COLUMNS:
            if r.get(k):
                r[k] = int(r[k])
        for k in FLOAT_COLUMNS:
            r[k] = float(r[k]) if r.get(k) else None
        r["hit"] = r.get("hit") or ""
    return rows


def write_episodes(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: _fmt(v) for k, v in r.items()} for r in rows)
    print(f"saved {path}")


def run(condition: str, controller: str) -> None:
    """Evaluate one controller on the test seeds under one condition, fresh controller per scene seeded by the scene seed"""
    make, params, _ = CONTROLLERS[controller]
    scenes = [CONDITIONS[condition](s) for s in TEST_SEEDS]
    print(f"running {controller} on {condition} ({len(scenes)} scenes)")
    write_episodes(evaluate(make, scenes, controller, params), episode_csv(condition, controller))


def report(conditions: list[str], controllers: list[str]) -> None:
    """Summary, paired gamma - alpha and collisions by hit per condition from the CSVs; writes E2_CSV"""
    table = []
    for condition in conditions:
        runs = {}
        for c in controllers:
            path = episode_csv(condition, c)
            if path.exists():
                runs[c] = load_episodes(path)
            else:
                print(f"{path} not found, {condition} / {c} skipped")
        if not runs:
            continue

        print(f"\n=== {condition}, {len(next(iter(runs.values())))} test scenes")
        print(
            f"{'controller':<10} {'success':>7} {'95% CI':>13} {'coll':>6} {'tout':>6} {'cost':>17} "
            f"{'steps':>6} {'ESS':>7} {'ms':>6} {'w_policy':>8}"
        )
        for c, rows in runs.items():
            s = summarize(rows)
            w = [r["w_policy"] for r in rows if r["w_policy"] is not None]
            row = {"condition": condition, "controller": c, "N": CONTROLLERS[c][1].get("N", ""), **s}
            row["mean_w_policy"] = sum(w) / len(w) if w else math.nan
            table.append(row)
            w_text = "-" if not w else f"{row['mean_w_policy']:.3f}"
            ess_text = "-" if math.isnan(s["mean_ess"]) else f"{s['mean_ess']:.1f}"
            print(
                f"{c:<10} {s['success_rate']:7.1%} {s['success_ci_low']:6.1%}-{s['success_ci_high']:6.1%} "
                f"{s['collision_rate']:6.1%} {s['timeout_rate']:6.1%} "
                f"{s['mean_cost_success']:8.1f} +- {s['se_cost_success']:5.1f} {s['mean_steps_success']:6.1f} "
                f"{ess_text:>7} {s['ms_per_step']:6.2f} {w_text:>8}"
            )

        if "alpha" in runs and "gamma" in runs:
            by_seed = {c: {r["scene_seed"]: r for r in runs[c]} for c in ("gamma", "alpha")}
            n, diff, se, cheaper = _paired_diff(by_seed["gamma"], by_seed["alpha"])
            print(f"paired gamma - alpha on {n} scenes both solve: {diff:+.1f} +- {se:.1f}, gamma cheaper in {cheaper:.1%}")
            gamma_row = next(r for r in table if r["condition"] == condition and r["controller"] == "gamma")
            gamma_row.update({"n_paired": n, "diff_ga": diff, "se_ga": se, "cheaper_ga": cheaper})

        for c, rows in runs.items():
            print(f"{c}: ", end="")
            print_collisions(rows)

    if not table:
        print("nothing to report")
        return
    fields = list(dict.fromkeys(k for r in table for k in r))
    with E2_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows({k: _fmt(v) for k, v in r.items()} for r in table)
    print(f"\nsaved {E2_CSV}")


def _first_seed(condition: str, wanted: dict[str, str]) -> int | None:
    """First test seed whose outcomes match wanted (controller -> outcome) in the condition's per-episode CSVs"""
    outcomes = {c: {r["scene_seed"]: r["outcome"] for r in load_episodes(episode_csv(condition, c))} for c in wanted}
    return next((s for s in TEST_SEEDS if all(outcomes[c].get(s) == o for c, o in wanted.items())), None)


def gifs() -> None:
    """Replays: per condition the first seed where beta collided and gamma succeeded; rotated, gamma's first timeout"""
    import numpy as np

    for condition, make_cond in CONDITIONS.items():
        seed = _first_seed(condition, {"beta": "collision", "gamma": "success"})
        if seed is None:
            print(f"{condition}: no seed where beta collided and gamma succeeded")
            continue
        print(f"\n=== {condition}, seed {seed}: beta collided, gamma succeeded")
        for c in ("beta", "gamma"):
            replay(CONTROLLERS[c][0], seed, f"{condition}_{c}", scene=make_cond(seed), out_dir=E2_REPLAY_DIR)

    seed = _first_seed("rotated", {"gamma": "timeout"})
    if seed is None:
        print("rotated: no gamma timeout")
        return
    print(f"\n=== rotated, seed {seed}: gamma timed out")
    scene = CONDITIONS["rotated"](seed)
    r = replay(CONTROLLERS["gamma"][0], seed, "rotated_gamma", scene=scene, out_dir=E2_REPLAY_DIR)
    X = np.asarray(r["trajectory"])
    dist = np.linalg.norm(X[:, :2] - scene.goal, axis=1)
    outside = np.flatnonzero(dist >= NEAR_GOAL)
    stays = int(outside[-1]) + 1 if len(outside) else 0  # first step from which every later state is near the goal
    tail = r["debug"][-TAIL:]
    s_min = np.array([float(d["S"].min()) for d in tail])
    spread = np.array([float(d["S"].median() - d["S"].min()) for d in tail])  # cost gaps that set the weights, vs lambda
    print(f"last step {r['steps']}: distance to the goal {dist[-1]:.3f} m, speed {np.linalg.norm(X[-1, 2:]):.3f} m/s")
    print(f"within {NEAR_GOAL} m of the goal from step {stays} on" if stays < len(X) else f"never stays within {NEAR_GOAL} m")
    print(f"last {len(tail)} steps: mean w_policy {np.mean([float(d['w_policy']) for d in tail]):.3f}, "
          f"S.min {s_min.min():.2f} to {s_min.max():.2f}, median(S) - S.min {spread.mean():.2f} on average, "
          f"mean ESS {np.mean([float(d['ess']) for d in tail]):.1f}")
    ra = replay(CONTROLLERS["alpha"][0], seed, "rotated_alpha", scene=scene, out_dir=E2_REPLAY_DIR)
    outcome = "success" if ra["success"] else "collision" if ra["collision"] else "timeout"
    print(f"alpha (N = {E2_N}) on the same scene: {outcome} after {ra['steps']} steps")


def load_table(path: Path = E2_CSV) -> list[dict]:
    """Rows of e2_ood.csv, numbers parsed (empty cells and nan become nan)"""
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    text = ("condition", "controller")
    return [{k: v if k in text else (float(v) if v else math.nan) for k, v in r.items()} for r in rows]


def plot(path: Path = E2_CSV) -> None:
    """(a) success rate per condition and controller, (b) paired cost difference gamma - alpha, (c) gamma's mean w_policy"""
    setup_style()
    import matplotlib.pyplot as plt
    import numpy as np

    rows = load_table(path)
    conditions = list(dict.fromkeys(r["condition"] for r in rows))
    get = {(r["condition"], r["controller"]): r for r in rows}
    x = np.arange(len(conditions))
    fig, (ax_s, ax_d, ax_w) = plt.subplots(1, 3, figsize=(3 * PANEL_SIZE, PANEL_SIZE * 0.9), layout="constrained")

    controllers = [c for c in PLOT_STYLE if any((cond, c) in get for cond in conditions)]
    width = BAR_GROUP / len(controllers)
    for k, c in enumerate(controllers):
        label, style = PLOT_STYLE[c]
        xs, p, err = [], [], [[], []]
        for i, cond in enumerate(conditions):
            if (cond, c) in get:
                r = get[(cond, c)]
                xs.append(x[i] + (k - (len(controllers) - 1) / 2) * width)
                p.append(r["success_rate"])
                err[0].append(r["success_rate"] - r["success_ci_low"])
                err[1].append(r["success_ci_high"] - r["success_rate"])
        ax_s.bar(xs, p, width, yerr=err, capsize=2, error_kw={"linewidth": 0.8}, label=label, **style)
    ax_s.set_ylim(0, 1.05)
    ax_s.set_ylabel("success rate")
    ax_s.set_title(f"(a) success rate, 95% Wilson CI ($N$ = {E2_N})")

    paired = [(i, get[(cond, "gamma")]) for i, cond in enumerate(conditions) if (cond, "gamma") in get]
    paired = [(i, r) for i, r in paired if not math.isnan(r["diff_ga"])]
    gamma_color = PLOT_STYLE["gamma"][1]["color"]
    ax_d.axhline(0.0, color=COLOR_REFERENCE, linewidth=0.8, zorder=1)
    ax_d.errorbar(
        [x[i] for i, _ in paired], [r["diff_ga"] for _, r in paired], yerr=[r["se_ga"] for _, r in paired],
        color=gamma_color, marker="o", markersize=4, linestyle="none", capsize=2.5,
    )
    ax_d.set_ylabel(r"cost $\gamma$ $-$ cost $\alpha$ (paired)")
    ax_d.set_title(r"(b) paired cost difference $\pm$ SE")
    ax_d.text(0.03, 0.04, r"below 0: $\gamma$ cheaper", transform=ax_d.transAxes, fontsize=9)
    lo = min(r["diff_ga"] - r["se_ga"] for _, r in paired)
    ax_d.set_ylim(1.15 * lo, 0.1 * abs(lo))

    w = [(i, get[(cond, "gamma")]["mean_w_policy"]) for i, cond in enumerate(conditions) if (cond, "gamma") in get]
    ax_w.bar([x[i] for i, _ in w], [v for _, v in w], 0.5, color=gamma_color)
    ax_w.axhline(POLICY_FRACTION, color=COLOR_REFERENCE, linestyle="--", linewidth=1.0, zorder=1, label="share of policy samples")
    ax_w.set_ylim(0, 1.0)
    ax_w.set_ylabel(r"mean weight of the policy samples")
    ax_w.set_title(r"(c) $\gamma$: weight of the policy samples")

    for ax in (ax_s, ax_d, ax_w):
        ax.set_xticks(x, conditions)
        ax.set_xlim(-0.6, len(conditions) - 0.4)
        ax.tick_params(axis="x", which="both", length=0)
    handles, labels = ax_s.get_legend_handles_labels()
    h_w, l_w = ax_w.get_legend_handles_labels()
    fig.legend(handles + h_w, labels + l_w, loc="outside lower center", ncols=5)
    save_figure(fig, "e2_ood", (".png", ".pdf"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E2: controllers under distribution shift of the scenes")
    parser.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    parser.add_argument("--controllers", nargs="+", choices=list(CONTROLLERS), default=list(CONTROLLERS))
    parser.add_argument("--plot-only", action="store_true", help="run nothing, report from the CSV files")
    parser.add_argument("--gifs", action="store_true", help="replays into results/e2/replay/ instead of the experiment")
    args = parser.parse_args()
    if args.gifs:
        gifs()
        raise SystemExit

    if not args.plot_only:
        for condition in args.conditions:
            for controller in args.controllers:
                run(condition, controller)
    report(["nominal"] + list(CONDITIONS), list(CONTROLLERS))  # everything on disk, so e2_ood.csv stays complete
    plot()
