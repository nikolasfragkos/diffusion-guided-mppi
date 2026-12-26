"""Experiment E6: alpha, gamma, delta, beta and the expert on the unicycle's gap scenes"""

import argparse
import math
import sys
from dataclasses import replace
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for env, evaluate and controllers

from controllers import make_alpha, make_beta, make_dial, make_expert, make_gamma
from e1_samples import ALPHA_CSV, ALPHA_LABEL, BETA_LABEL, EXPERT_LABEL, GAMMA_CSV, GAMMA_LABEL, _paired_diff, _write_rows, load_rows
from e2_ood import load_episodes, write_episodes
from e4_timing import E4_ROUNDS, print_timing, run_timing
from e5_dial import COLORS, _read
from env import COLOR_REFERENCE, E6_TEST_SEEDS, PALETTE, PANEL_SIZE, RESULTS_DIR, save_figure, setup_style
from env_unicycle import GapScene, make_gap_scene
from evaluate import evaluate, replay, summarize
from flow_policy import EULER_STEPS, UNICYCLE_CHECKPOINT
from mppi import EXPERT_CONFIG

E6_NS = (4, 8, 16, 32, 64, 128, 256)  # rollouts per control step of alpha, gamma and delta
E6_ANNEAL = 2  # delta's iterations at E6_NS
E6_LARGE_N, E6_LARGE_ANNEAL = 1024, 4  # alpha, and delta with more iterations
E6_FEW_EULER, E6_EULER_NS = 5, (64, 256)  # gamma with fewer Euler steps
E6_DIR = RESULTS_DIR / "e6"  # per-episode CSVs, <run>.csv
E6_CSV = RESULTS_DIR / "e6_unicycle.csv"
E6_TIMING_CSV = RESULTS_DIR / "e6_timing.csv"
E6_TIMING_SEEDS = E6_TEST_SEEDS[:20]
HITS = ("border", "gap wall", "extra circle")
E6_REPLAY_DIR = E6_DIR / "replay"
E6_PLAIN_NS = (64, 256)  # --plain: alpha and gamma with the straight-line goal cost
E6_PLAIN_CSV = RESULTS_DIR / "e6_plain.csv"
GIF_RUNS = ("alpha_N64", "gamma_N64")  # --gifs: both on every seed of GIF_CASES
GIF_CASES = (("timeout", "success"), ("collision", "success"), ("success", "failure"))  # outcomes of GIF_RUNS; failure: timeout or collision


def _runs() -> dict[str, tuple[dict[str, Any], Callable]]:
    """Run name -> (labels as in the E4 timing, factory taking seed=); every policy from UNICYCLE_CHECKPOINT"""
    runs = {}

    def add(name: str, make: Callable, controller: str, N: int | None, n_euler: int | None = None, n_anneal: int | None = None) -> None:
        runs[name] = ({"controller": controller, "N": N, "n_euler": n_euler, "n_anneal": n_anneal}, make)

    for N in (*E6_NS, E6_LARGE_N):
        add(f"alpha_N{N}", partial(make_alpha, N=N), "alpha", N)
    gamma = partial(make_gamma, ckpt=UNICYCLE_CHECKPOINT)
    for N in E6_NS:
        add(f"gamma_N{N}", partial(gamma, N=N), "gamma", N, n_euler=EULER_STEPS)
    for N in E6_EULER_NS:
        add(f"gamma_N{N}_E{E6_FEW_EULER}", partial(gamma, N=N, n_euler=E6_FEW_EULER), "gamma", N, n_euler=E6_FEW_EULER)
    for N, i in [(N, E6_ANNEAL) for N in E6_NS] + [(E6_LARGE_N, E6_LARGE_ANNEAL)]:
        add(f"dial_N{N}_I{i}", partial(make_dial, N=N, n_anneal=i), "dial", N, n_anneal=i)
    add("beta", partial(make_beta, ckpt=UNICYCLE_CHECKPOINT), "beta", None, n_euler=EULER_STEPS)
    add("expert", make_expert, "expert", EXPERT_CONFIG.N)
    return runs


RUNS = _runs()
PLAIN_RUNS = {f"plain_{c}_N{N}": RUNS[f"{c}_N{N}"] for c in ("alpha", "gamma") for N in E6_PLAIN_NS}
gap_scene = lru_cache(maxsize=None)(make_gap_scene)  # one scene and distance map per seed for all runs


@lru_cache(maxsize=None)
def plain_scene(seed: int) -> GapScene:
    """The same scene with W_G * ||p - g||^2 as goal cost; the policy's observation still holds the map's descent direction"""
    return replace(gap_scene(seed), use_map=False)


def run(name: str) -> None:
    """Evaluate one of RUNS or PLAIN_RUNS on the E6 test scenes, fresh controller per scene seeded by the scene seed"""
    (labels, make), scene = (PLAIN_RUNS[name], plain_scene) if name in PLAIN_RUNS else (RUNS[name], gap_scene)
    params = {k: labels[k] for k in ("N", "n_anneal") if labels[k] is not None and name != "expert"}
    print(f"running {name} ({len(E6_TEST_SEEDS)} scenes)", flush=True)
    write_episodes(evaluate(make, [scene(s) for s in E6_TEST_SEEDS], labels["controller"], params), E6_DIR / f"{name}.csv")


def hit_kind(hit: str, scene: GapScene) -> str:
    """The hit column as one of HITS; the wall segments come first in scene.obstacles, one more than the gaps"""
    if hit == "wall":  # evaluate's name for the world border
        return "border"
    return "gap wall" if int(hit) <= len(scene.gaps) else "extra circle"


def _only(a: dict[int, dict], b: dict[int, dict]) -> tuple[int, int]:
    """Number of scenes that only a solves and that only b solves"""
    ok = [{s for s, r in run.items() if r["outcome"] == "success"} for run in (a, b)]
    return len(ok[0] - ok[1]), len(ok[1] - ok[0])


def _median_diff(a: dict[int, dict], b: dict[int, dict]) -> float:
    """Median cost difference a - b on the scenes both solve"""
    d = [a[s]["cost"] - b[s]["cost"] for s in a if a[s]["outcome"] == b[s]["outcome"] == "success"]
    return float(np.median(d)) if d else math.nan


def report() -> None:
    """Summary and collisions per run, and gamma against alpha and delta per N, from the CSVs on disk; writes E6_CSV"""
    episodes = {}
    for name in RUNS:
        path = E6_DIR / f"{name}.csv"
        if path.exists():
            episodes[name] = {r["scene_seed"]: r for r in load_episodes(path)}
        else:
            print(f"{path} not found, skipped")
    if not episodes:
        print("nothing to report")
        return

    table = {}
    print(f"\n{len(E6_TEST_SEEDS)} E6 test scenes; collisions by hit with their median step")
    print(
        f"{'run':<13} {'success':>7} {'95% CI':>13} {'coll':>4} {'tout':>4} {'cost':>16} {'steps':>6} {'ESS':>6} {'w_policy':>8}"
        + "".join(f" {h:>14}" for h in HITS)
    )
    for name, by_seed in episodes.items():
        rows = list(by_seed.values())
        s = summarize(rows)
        w = [r["w_policy"] for r in rows if r["w_policy"] is not None]
        steps = {h: [] for h in HITS}
        for r in rows:
            if r["hit"]:
                steps[hit_kind(r["hit"], gap_scene(r["scene_seed"]))].append(r["steps"])
        row = {"run": name, **RUNS[name][0], **s, "mean_w_policy": sum(w) / len(w) if w else None}
        for h in HITS:
            key = h.replace(" ", "_")
            row[f"hit_{key}"], row[f"step_{key}"] = len(steps[h]), float(np.median(steps[h])) if steps[h] else None
        row.update(dict.fromkeys(
            ("only_gamma_vs_alpha", "only_alpha", "n_paired", "diff_ga", "se_ga", "median_ga", "cheaper_ga", "only_gamma_vs_dial", "only_dial")
        ))
        table[name] = row
        w_text = "-" if not w else f"{row['mean_w_policy']:.3f}"
        ess_text = "-" if math.isnan(s["mean_ess"]) else f"{s['mean_ess']:.1f}"
        hit_text = "".join(f" {f'{len(v)} (step {np.median(v):g})' if v else '0':>14}" for v in steps.values())
        print(
            f"{name:<13} {s['success_rate']:7.1%} {s['success_ci_low']:6.1%}-{s['success_ci_high']:6.1%} "
            f"{round(s['collision_rate'] * s['n']):4d} {round(s['timeout_rate'] * s['n']):4d} "
            f"{s['mean_cost_success']:8.1f} +- {s['se_cost_success']:4.1f} {s['mean_steps_success']:6.1f} "
            f"{ess_text:>6} {w_text:>8}{hit_text}"
        )

    print("\ngamma against alpha and delta at the same N: scenes only one of them solves; paired cost on the scenes both solve")
    print(
        f"{'N':>4} {'only gamma':>10} {'only alpha':>10} {'both':>5} {'mean gamma - alpha':>18} {'median':>8} {'cheaper':>7}"
        f"   {'only gamma':>10} {'only delta':>10}"
    )
    for N in E6_NS:
        gamma, alpha, dial = (episodes.get(n) for n in (f"gamma_N{N}", f"alpha_N{N}", f"dial_N{N}_I{E6_ANNEAL}"))
        if gamma is None:
            continue
        row = table[f"gamma_N{N}"]
        line = f"{N:>4}"
        if alpha is not None:
            row["only_gamma_vs_alpha"], row["only_alpha"] = _only(gamma, alpha)
            row["n_paired"], row["diff_ga"], row["se_ga"], row["cheaper_ga"] = _paired_diff(gamma, alpha)
            row["median_ga"] = _median_diff(gamma, alpha)
            diff_text = f"{row['diff_ga']:+.1f} +- {row['se_ga']:.1f}"
            line += (
                f" {row['only_gamma_vs_alpha']:>10} {row['only_alpha']:>10} {row['n_paired']:>5} {diff_text:>18} "
                f"{row['median_ga']:+8.1f} {row['cheaper_ga']:7.1%}"
            )
        else:
            line += f" {'-':>10} {'-':>10} {'-':>5} {'-':>18} {'-':>8} {'-':>7}"
        if dial is not None:
            row["only_gamma_vs_dial"], row["only_dial"] = _only(gamma, dial)
            line += f"   {row['only_gamma_vs_dial']:>10} {row['only_dial']:>10}"
        print(line)
    print()
    _write_rows(list(table.values()), E6_CSV)


def report_plain() -> None:
    """Outcomes and mean w_policy of PLAIN_RUNS from the CSVs on disk; writes E6_PLAIN_CSV without costs, which the map cost is not comparable to"""
    rows = []
    print(f"\n{len(E6_TEST_SEEDS)} E6 test scenes, straight-line goal cost")
    print(f"{'run':<16} {'success':>7} {'95% CI':>13} {'coll':>4} {'tout':>4} {'w_policy':>8}")
    for name, (labels, _) in PLAIN_RUNS.items():
        path = E6_DIR / f"{name}.csv"
        if not path.exists():
            print(f"{path} not found, skipped")
            continue
        episodes = load_episodes(path)
        s = summarize(episodes)
        n = {o: sum(r["outcome"] == o for r in episodes) for o in ("success", "collision", "timeout")}
        w = [r["w_policy"] for r in episodes if r["w_policy"] is not None]
        rows.append({
            "run": name, "controller": labels["controller"], "N": labels["N"], "n": s["n"],
            **{k: s[k] for k in ("success_rate", "success_ci_low", "success_ci_high")},
            "successes": n["success"], "collisions": n["collision"], "timeouts": n["timeout"],
            "mean_w_policy": sum(w) / len(w) if w else None,
        })
        w_text = f"{rows[-1]['mean_w_policy']:.3f}" if w else "-"
        print(f"{name:<16} {s['success_rate']:7.1%} {s['success_ci_low']:6.1%}-{s['success_ci_high']:6.1%} "
              f"{n['collision']:4d} {n['timeout']:4d} {w_text:>8}")
    if rows:
        _write_rows(rows, E6_PLAIN_CSV)


def plot() -> None:
    """Success rate (a) on E1's problem and (b) on the unicycle against N, (c) on the unicycle against time per step"""
    missing = [p for p in (E6_CSV, E6_TIMING_CSV, ALPHA_CSV, GAMMA_CSV) if not p.exists()]
    if missing:
        print(f"no figure, not found: {', '.join(map(str, missing))}")
        return
    setup_style()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

    rows = _read(E6_CSV)
    time_ms = {(r["controller"], r["N"], r["n_euler"], r["n_anneal"]): r["median_ms"] for r in _read(E6_TIMING_CSV)}

    def draw(ax, data: list[dict], x: list[float], **style) -> None:
        """Success rate with its Wilson interval"""
        p = [r["success_rate"] for r in data]
        ci = [[pi - r["success_ci_low"] for pi, r in zip(p, data)], [r["success_ci_high"] - pi for pi, r in zip(p, data)]]
        ax.errorbar(x, p, yerr=ci, **{"marker": "o", "markersize": 4, "linewidth": 1.2, "capsize": 2.5, **style})

    fig, (ax_e1, ax_n, ax_t) = plt.subplots(1, 3, figsize=(3 * PANEL_SIZE, PANEL_SIZE), sharey=True, layout="constrained")
    ax_n.sharex(ax_e1)

    # (a)
    for path, c in ((ALPHA_CSV, "alpha"), (GAMMA_CSV, "gamma")):
        data = [r for r in load_rows(path) if r["N"] <= E6_NS[-1]]
        draw(ax_e1, data, [r["N"] for r in data], color=COLORS[c])

    # (b) and (c)
    hollow = {"markerfacecolor": "white", "linestyle": "none"}
    series = (  # controller, n_euler, n_anneal, style; None: not a setting of this controller
        ("alpha", None, None, {"color": COLORS["alpha"], "label": ALPHA_LABEL}),
        ("dial", None, E6_ANNEAL, {"color": COLORS["dial"], "marker": "s", "label": rf"($\delta$) annealed, $I$ = {E6_ANNEAL}"}),
        ("dial", None, E6_LARGE_ANNEAL, {"color": COLORS["dial"], "marker": "s", "label": rf"($\delta$), $I$ = {E6_LARGE_ANNEAL}", **hollow}),
        ("gamma", EULER_STEPS, None, {"color": COLORS["gamma"], "label": GAMMA_LABEL}),
        ("gamma", E6_FEW_EULER, None, {"color": COLORS["gamma"], "marker": "D", "label": rf"($\gamma$), {E6_FEW_EULER} Euler steps", **hollow}),
    )
    for controller, n_euler, n_anneal, style in series:
        data = [r for r in rows if (r["controller"], r["n_euler"], r["n_anneal"]) == (controller, n_euler, n_anneal)]
        if (controller, n_euler) != ("gamma", E6_FEW_EULER):  # only in (c), so (b) has one gamma per N
            draw(ax_n, data, [r["N"] for r in data], **style)
        draw(ax_t, data, [time_ms[controller, r["N"], n_euler, n_anneal] for r in data], **style)
    refs = {"expert": (EXPERT_LABEL, COLOR_REFERENCE, "--"), "beta": (BETA_LABEL, PALETTE[3], ":")}
    for r in rows:
        if r["controller"] in refs:
            label, color, line = refs[r["controller"]]
            ax_n.axhline(r["success_rate"], label=label, color=color, linestyle=line, linewidth=1.2, zorder=1)

    ax_e1.set_ylim(-0.05, 1.05)
    ax_e1.set_ylabel("success rate")
    ax_e1.set_title("(a) double integrator")
    ax_n.set_title("(b) unicycle")
    ax_t.set_title("(c) unicycle, against time")
    Ns = (*E6_NS, E6_LARGE_N)
    ax_e1.set_xscale("log", base=2)
    for ax in (ax_e1, ax_n):
        ax.xaxis.set_major_locator(FixedLocator(Ns))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticks(Ns, [str(n) for n in Ns])
        ax.set_xlabel("samples per control step $N$")
    ax_t.set_xscale("log")
    ax_t.xaxis.set_major_locator(FixedLocator((1, 2, 5, 10)))
    ax_t.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax_t.xaxis.set_minor_locator(NullLocator())
    ax_t.set_xlim(1, 12)
    ax_t.set_xlabel("median ms per control step")
    entries = {label: h for ax in (ax_n, ax_t) for h, label in zip(*ax.get_legend_handles_labels())}
    fig.legend(entries.values(), entries.keys(), loc="outside lower center", ncols=4)
    save_figure(fig, "e6_unicycle", (".png", ".pdf"))


def gifs() -> None:
    """Replays of GIF_RUNS on the first test seed of every case in GIF_CASES"""
    outcomes = [{r["scene_seed"]: r["outcome"] for r in load_episodes(E6_DIR / f"{name}.csv")} for name in GIF_RUNS]

    def matches(outcome: str, wanted: str) -> bool:
        return outcome != "success" if wanted == "failure" else outcome == wanted

    for case in GIF_CASES:
        text = ", ".join(f"{name} {wanted}" for name, wanted in zip(GIF_RUNS, case))
        seed = next((s for s in E6_TEST_SEEDS if all(matches(o[s], wanted) for o, wanted in zip(outcomes, case))), None)
        if seed is None:
            print(f"no seed with {text}")
            continue
        print(f"\n=== {text}: seed {seed}")
        for name in GIF_RUNS:
            replay(RUNS[name][1], seed, name, scene=gap_scene(seed), out_dir=E6_REPLAY_DIR)


def timing(quick: bool) -> None:
    """Time per control step of every run, measured as in E4 with one thread; writes E6_TIMING_CSV unless quick"""
    torch.set_num_threads(1)
    seeds, rounds = (E6_TIMING_SEEDS[:1], 1) if quick else (E6_TIMING_SEEDS, E4_ROUNDS)
    rows = run_timing(seeds, rounds, 1, list(RUNS.values()), make_gap_scene)
    print_timing(rows)
    if not quick:
        _write_rows(rows, E6_TIMING_CSV)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E6: the controllers on the unicycle's gap scenes")
    parser.add_argument("--only", nargs="+", choices=[*RUNS, *PLAIN_RUNS], metavar="RUN", help=f"evaluate only these runs: {', '.join(RUNS)}; with --plain: {', '.join(PLAIN_RUNS)}")
    parser.add_argument("--plot-only", action="store_true", help="run nothing, report and redraw the figure from the CSV files")
    parser.add_argument("--gifs", action="store_true", help="replays into results/e6/replay/ instead of the experiment")
    parser.add_argument("--plain", action="store_true", help="alpha and gamma with the straight-line goal cost instead of the experiment")
    parser.add_argument("--timing", action="store_true", help="milliseconds per control step instead of the experiment, on an idle machine")
    parser.add_argument("--quick", action="store_true", help="with --timing: one scene and one round, saves nothing")
    args = parser.parse_args()
    if args.quick and not args.timing:
        parser.error("--quick applies to --timing only")
    if (args.timing or args.gifs) and (args.only or args.plot_only or args.plain) or (args.timing and args.gifs):
        parser.error("--timing and --gifs run alone, without --only, --plot-only or --plain")
    runs = PLAIN_RUNS if args.plain else RUNS
    if not set(args.only or ()) <= set(runs):
        parser.error("--only: the plain_ runs need --plain, the others go without it")
    if args.timing:
        timing(args.quick)
        raise SystemExit
    if args.gifs:
        gifs()
        raise SystemExit

    if not args.plot_only:
        for name in args.only or runs:
            run(name)
    if args.plain:
        report_plain()
        raise SystemExit
    report()  # everything on disk, so e6_unicycle.csv stays complete
    plot()
