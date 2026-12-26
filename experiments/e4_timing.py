"""Experiment E4: Euler steps of the flow policy and time per control step"""

import argparse
import csv
import platform
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for env, evaluate and controllers

from controllers import get_policy, make_alpha, make_beta, make_dial, make_dial_gamma, make_expert, make_gamma
from e1_samples import ALPHA_LABEL, E1_NS, EXPERT_LABEL, GAMMA_LABEL, _paired_diff, _write_rows
from e2_ood import load_episodes, write_episodes
from env import (
    COLOR_LINE,
    COLOR_REFERENCE,
    COLOR_TRAJ,
    DT,
    PALETTE,
    PANEL_SIZE,
    RESULTS_DIR,
    TEST_SEEDS,
    Scene,
    make_scene,
    rollout,
    run_episode,
    save_figure,
    setup_style,
    symmetric_scene,
)
from evaluate import EVAL_DIR, _fmt, evaluate, summarize
from flow_policy import EULER_STEPS, FLOW_CHECKPOINT
from mppi import EXPERT_CONFIG
from obs import encode_obs

E4_SCENES = TEST_SEEDS[:20]
E4_ROUNDS = 2  # passes over the scenes
WARMUP = 5  # first steps of every episode left out of the median and the 95th percentile
E4_ALPHA_NS = E1_NS + (2048, 4096, 8192)
E4_FEW_EULER = (1, 2, 5)  # besides the default EULER_STEPS
E4_EULER_NS = (64, 256)  # gamma's N at E4_FEW_EULER
E4_DIAL = ((64, 2), (256, 2), (64, 4), (256, 4), (1024, 4), (4096, 4))  # (N, n_anneal) of delta
E4_DIAL_GAMMA = ((64, 2), (256, 2))  # and of epsilon
E4_CSV = RESULTS_DIR / "e4_timing.csv"
E4_DIR = RESULTS_DIR / "e4"  # --euler: per-episode CSVs
E4_EULER_CSV = RESULTS_DIR / "e4_euler.csv"

BUDGETS = (2, 5, 10, 20)  # ms per control step
BREAK_EVEN_N = 64  # gamma's N in the break-even and offline-cost analysis
COLLECT_SECONDS = 7.8 * 60  # python collect_data.py on the reference machine, 1000 expert episodes
E4_BUDGET_CSV = RESULTS_DIR / "e4_budget.csv"
E4_OFFLINE_CSV = RESULTS_DIR / "e4_offline.csv"
PARETO_EULER = {2: "s", 5: "D"}  # gamma's fewer Euler steps in e4_pareto -> open marker
LABEL_LEFT, LABEL_RIGHT, LABEL_ABOVE, LABEL_BELOW = (-5, 0), (5, 0), (0, 5), (0, -5)  # offsets in pt
SUCCESS_LABELS = {  # e4_pareto (a): (controller, N, n_euler) -> label offset, default LABEL_ABOVE
    ("alpha", 8, None): LABEL_LEFT, ("alpha", 16, None): LABEL_LEFT, ("alpha", 32, None): LABEL_LEFT,
    ("alpha", 128, None): LABEL_RIGHT,
    ("gamma", 8, 10): LABEL_RIGHT, ("gamma", 16, 10): LABEL_RIGHT, ("gamma", 32, 10): LABEL_RIGHT,
    ("gamma", 128, 10): LABEL_RIGHT, ("gamma", 256, 10): (-5, -6),
    ("gamma", 64, 2): LABEL_LEFT, ("gamma", 256, 2): (3, 14), ("gamma", 64, 5): LABEL_LEFT, ("gamma", 256, 5): LABEL_LEFT,
}
ZOOM_X, ZOOM_Y = (1.5, 38.0), (1150.0, 1262.0)  # e4_pareto (b): range of the inset
ZOOM_LABELS = {  # the same for the inset of (b)
    ("alpha", 1024, None): (-4, -2), ("gamma", 32, 10): LABEL_RIGHT, ("gamma", 128, 10): LABEL_RIGHT,
    ("gamma", 256, 10): LABEL_BELOW, ("gamma", 1024, 10): LABEL_BELOW,
    ("gamma", 256, 2): LABEL_BELOW, ("gamma", 64, 5): LABEL_BELOW, ("gamma", 256, 5): LABEL_BELOW,
}
PHASE_BARS = (  # (controller, N, n_euler) of the bars in e4_phases, top to bottom
    ("alpha", 64, None), ("alpha", 1024, None), ("alpha", 4096, None),
    ("gamma", 64, 10), ("gamma", 256, 10), ("gamma", 1024, 10), ("gamma", 64, 5), ("gamma", 256, 5),
    ("beta", None, 10), ("expert", 2048, None),
)
PHASES = (  # column of E4_CSV, legend label, color
    ("policy_ms", "policy", PALETTE[1]),
    ("rollout_ms", "rollouts + cost", COLOR_TRAJ),
    ("other_ms", "other", COLOR_LINE),
)

EULER_COUNTS = (1, 2, 5, 10)  # Euler steps per sampled chunk
SPREAD_CHUNKS = 200  # --spread: chunks per number of Euler steps
SPREAD_SEED = 0  # --spread: generator seed, so every row starts from the same noise


def print_spread() -> None:
    """Spread of the flow chunks from the start of the symmetric scene, per number of Euler steps"""
    scene = symmetric_scene()
    x0 = np.array([*scene.start, 0.0, 0.0], dtype=np.float32)  # at rest
    obs = encode_obs(x0, scene)
    policy = get_policy(FLOW_CHECKPOINT)
    y_mid = float(scene.start[1])  # mirror axis y = 5

    print(f"{SPREAD_CHUNKS} flow chunks from the start of the symmetric scene, generator seed {SPREAD_SEED}")
    print(f"{'n_steps':>7} {'chunk std [m/s^2]':>18} {'final y std [m]':>16} {f'above y = {y_mid:g}':>12}")
    for n_steps in EULER_COUNTS:
        gen = torch.Generator().manual_seed(SPREAD_SEED)
        U = policy.chunks(obs, SPREAD_CHUNKS, gen, n_steps=n_steps)  # [n, H, 2]
        y_end = rollout(torch.as_tensor(x0), U)[:, -1, 1]  # [n]
        chunk_std = U.std(dim=0).mean().item()  # over the chunks, then averaged over the 32 numbers
        above = (y_end > y_mid).float().mean().item()
        print(f"{n_steps:>7} {chunk_std:>18.3f} {y_end.std().item():>16.3f} {above:>12.1%}")


def cpu_model() -> str:
    """CPU name from platform.processor(), or from /proc/cpuinfo when that is empty or only the architecture"""
    name = platform.processor().strip()
    cpuinfo = Path("/proc/cpuinfo")
    if name in ("", platform.machine()) and cpuinfo.exists():  # Ubuntu returns "x86_64"
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return name or "unknown"


def controller_specs() -> list[tuple[dict[str, Any], Callable]]:
    """(CSV labels, factory taking seed=) of every timed controller; None where N, n_euler or n_anneal does not apply"""
    specs = [({"controller": "alpha", "N": N, "n_euler": None}, partial(make_alpha, N=N)) for N in E4_ALPHA_NS]
    specs += [({"controller": "gamma", "N": N, "n_euler": EULER_STEPS}, partial(make_gamma, N=N)) for N in E1_NS]
    specs.append(({"controller": "beta", "N": None, "n_euler": EULER_STEPS}, make_beta))
    specs.append(({"controller": "expert", "N": EXPERT_CONFIG.N, "n_euler": None}, make_expert))
    for n in E4_FEW_EULER:
        specs.append(({"controller": "beta", "N": None, "n_euler": n}, partial(make_beta, n_euler=n)))
        for N in E4_EULER_NS:
            specs.append(({"controller": "gamma", "N": N, "n_euler": n}, partial(make_gamma, N=N, n_euler=n)))
    for N, i in E4_DIAL:
        specs.append(({"controller": "dial", "N": N, "n_euler": None, "n_anneal": i}, partial(make_dial, N=N, n_anneal=i)))
    for N, i in E4_DIAL_GAMMA:
        labels = {"controller": "dial_gamma", "N": N, "n_euler": EULER_STEPS, "n_anneal": i}
        specs.append((labels, partial(make_dial_gamma, N=N, n_anneal=i)))
    return [({**labels, "n_anneal": labels.get("n_anneal")}, make) for labels, make in specs]


def run_timing(
    seeds: range,
    rounds: int,
    threads: int,
    specs: list[tuple[dict[str, Any], Callable]] | None = None,
    scene_factory: Callable[[int], Scene] = make_scene,
) -> list[dict[str, Any]]:
    """Time every controller of specs (default controller_specs()), one episode each in turn per scene and round; one row per controller"""
    specs = controller_specs() if specs is None else specs
    all_ms: list[list[float]] = [[] for _ in specs]  # every step
    late_ms: list[list[float]] = [[] for _ in specs]  # steps after the warm-up
    phase_s = [{"policy": 0.0, "rollout": 0.0} for _ in specs]
    t_start = time.perf_counter()
    for i in range(rounds):
        for seed in seeds:
            scene = scene_factory(seed)
            for k, (_, make) in enumerate(specs):
                c = make(seed=seed)
                c.profile = True
                ms = run_episode(c, scene)["ms"]
                all_ms[k] += ms
                late_ms[k] += ms[WARMUP:]
                for name, s in c.phase_s.items():
                    phase_s[k][name] += s
            print(f"round {i + 1}/{rounds}, scene {seed} done, {time.perf_counter() - t_start:.0f} s", flush=True)

    cpu = cpu_model()
    rows = []
    for (labels, _), ms, late, phases in zip(specs, all_ms, late_ms, phase_s):
        policy, rollouts = (1e3 * phases[name] / len(ms) for name in ("policy", "rollout"))
        rows.append({
            **labels,
            "median_ms": float(np.median(late)),
            "p95_ms": float(np.percentile(late, 95)),
            "policy_ms": policy,
            "rollout_ms": rollouts,
            "other_ms": float(np.mean(ms)) - policy - rollouts,
            "n_steps": len(ms),
            "threads": threads,
            "cpu": cpu,
            "torch": torch.__version__,
        })
    return rows


def fit_alpha(rows: list[dict[str, Any]]) -> tuple[float, float]:
    """t0 (ms) and c (ms per rollout) of the line t = t0 + c N through alpha's medians"""
    alpha = [r for r in rows if r["controller"] == "alpha"]
    c, t0 = np.polyfit([r["N"] for r in alpha], [r["median_ms"] for r in alpha], 1)
    return t0, c


def print_timing(rows: list[dict[str, Any]]) -> None:
    """Table of the rows and the linear fit of alpha's medians"""
    print(f"\n{rows[0]['cpu']}, torch {rows[0]['torch']}, {rows[0]['threads']} thread(s), times in ms per control step")
    print(f"{'controller':<10} {'N':>5} {'n_euler':>7} {'I':>2} {'median':>8} {'p95':>8} {'policy':>8} {'rollout':>8} {'other':>8} {'steps':>6}")
    for r in rows:
        N, n_euler, n_anneal = ("-" if r[k] is None else r[k] for k in ("N", "n_euler", "n_anneal"))
        print(
            f"{r['controller']:<10} {N:>5} {n_euler:>7} {n_anneal:>2} {r['median_ms']:8.3f} {r['p95_ms']:8.3f} "
            f"{r['policy_ms']:8.3f} {r['rollout_ms']:8.3f} {r['other_ms']:8.3f} {r['n_steps']:6d}"
        )
    t0, c = fit_alpha(rows)
    print(f"alpha, t = t0 + c N: t0 = {t0:.3f} ms, c = {1e3 * c:.3f} us per rollout")


def save_timing(rows: list[dict[str, Any]]) -> None:
    E4_CSV.parent.mkdir(parents=True, exist_ok=True)
    with E4_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: _fmt(v) for k, v in r.items()} for r in rows)
    print(f"saved {E4_CSV}")


def euler_csv(controller: str, N: int | None, n_euler: int) -> Path:
    """Per-episode CSV of one --euler run; the default EULER_STEPS is the test-set run in results/eval/"""
    name = controller if N is None else f"{controller}_N{N}"
    return EVAL_DIR / f"{name}.csv" if n_euler == EULER_STEPS else E4_DIR / f"{name}_E{n_euler}.csv"


def run_euler() -> None:
    """Beta and gamma with E4_FEW_EULER Euler steps on the test scenes"""
    scenes = [make_scene(s) for s in TEST_SEEDS]
    for n in E4_FEW_EULER:
        runs = [("beta", None, partial(make_beta, n_euler=n))]
        runs += [("gamma", N, partial(make_gamma, N=N, n_euler=n)) for N in E4_EULER_NS]
        for name, N, make in runs:
            params = {} if N is None else {"N": N}
            write_episodes(evaluate(make, scenes, name, params), euler_csv(name, N, n))


def report_euler() -> None:
    """Table over the number of Euler steps from the per-episode CSVs and E4_CSV; writes E4_EULER_CSV"""
    medians = {}
    if E4_CSV.exists():
        with E4_CSV.open(newline="") as f:
            medians = {(r["controller"], r["N"], r["n_euler"]): float(r["median_ms"]) for r in csv.DictReader(f)}
    else:
        print(f"{E4_CSV} not found, median_ms left empty")

    table = []
    for name, N in [("beta", None)] + [("gamma", N) for N in E4_EULER_NS]:
        alpha = None if N is None else {r["scene_seed"]: r for r in load_episodes(EVAL_DIR / f"alpha_N{N}.csv")}
        for n in (*E4_FEW_EULER, EULER_STEPS):
            rows = load_episodes(euler_csv(name, N, n))
            s = summarize(rows)
            w = [r["w_policy"] for r in rows if r["w_policy"] is not None]
            row = {
                "controller": name, "N": N, "n_euler": n,
                "success_rate": s["success_rate"], "success_ci_low": s["success_ci_low"], "success_ci_high": s["success_ci_high"],
                "collisions": sum(r["outcome"] == "collision" for r in rows),
                "mean_cost_success": s["mean_cost_success"], "se_cost_success": s["se_cost_success"],
                "mean_w_policy": sum(w) / len(w) if w else None,
                "n_paired": None, "diff_ga": None, "se_ga": None, "cheaper_ga": None,
                "median_ms": medians.get((name, "" if N is None else str(N), str(n))),
            }
            if alpha is not None:
                diff = _paired_diff({r["scene_seed"]: r for r in rows}, alpha)
                row.update(zip(("n_paired", "diff_ga", "se_ga", "cheaper_ga"), diff))
            table.append(row)

    print(f"\n{len(TEST_SEEDS)} test scenes; paired: cost minus alpha's at the same N, on the scenes both solve")
    print(
        f"{'controller':<10} {'N':>4} {'n_euler':>7} {'success':>7} {'95% CI':>13} {'coll':>4} {'cost':>17} "
        f"{'w_policy':>8} {'paired - alpha':>16} {'cheaper':>7} {'median ms':>9}"
    )
    for r in table:
        w_text = "-" if r["mean_w_policy"] is None else f"{r['mean_w_policy']:.3f}"
        diff_text = "-" if r["diff_ga"] is None else f"{r['diff_ga']:+.1f} +- {r['se_ga']:.1f}"
        cheaper_text = "-" if r["cheaper_ga"] is None else f"{r['cheaper_ga']:.1%}"
        ms_text = "-" if r["median_ms"] is None else f"{r['median_ms']:.2f}"
        print(
            f"{r['controller']:<10} {'-' if r['N'] is None else r['N']:>4} {r['n_euler']:>7} {r['success_rate']:7.1%} "
            f"{r['success_ci_low']:6.1%}-{r['success_ci_high']:6.1%} {r['collisions']:4d} "
            f"{r['mean_cost_success']:8.1f} +- {r['se_cost_success']:5.1f} {w_text:>8} {diff_text:>16} {cheaper_text:>7} {ms_text:>9}"
        )
    with E4_EULER_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows({k: _fmt(v) for k, v in r.items()} for r in table)
    print(f"saved {E4_EULER_CSV}")


def load_joined() -> list[dict[str, Any]]:
    """E4_CSV rows with numbers parsed, plus the test-set episodes by seed and their summary for alpha, gamma and the expert"""
    with E4_CSV.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["N"], r["n_euler"] = (int(r[k]) if r[k] else None for k in ("N", "n_euler"))
        for k in ("median_ms", "p95_ms", "policy_ms", "rollout_ms", "other_ms"):
            r[k] = float(r[k])
        if r["controller"] not in ("alpha", "gamma", "expert"):
            continue
        if r["controller"] == "expert":
            path = EVAL_DIR / "expert.csv"
        else:
            path = euler_csv(r["controller"], r["N"], r["n_euler"] or EULER_STEPS)
        episodes = load_episodes(path)
        r["episodes"] = {e["scene_seed"]: e for e in episodes}
        r.update({k: v for k, v in summarize(episodes).items() if k not in r})
    return rows


def _pick(rows: list[dict[str, Any]], controller: str, N: int | None, n_euler: int | None) -> dict[str, Any]:
    return next(r for r in rows if (r["controller"], r["N"], r["n_euler"]) == (controller, N, n_euler))


def report_budgets(rows: list[dict[str, Any]]) -> None:
    """Per budget: alpha's largest N, gamma's largest N at EULER_STEPS and gamma's cheapest run that fit; writes E4_BUDGET_CSV"""
    table = []
    print("\nbest use of a time budget (median ms per step); paired: cost minus the budget's alpha, on the scenes both solve")
    print(f"{'budget':>6}  {'choice':<16} {'N':>5} {'n_euler':>7} {'ms':>6} {'success':>7} {'cost':>16} {'paired - alpha':>16}")
    for budget in BUDGETS:
        fits = [r for r in rows if r["median_ms"] <= budget]
        alphas = [r for r in fits if r["controller"] == "alpha"]
        gammas = [r for r in fits if r["controller"] == "gamma"]
        alpha = max(alphas, key=lambda r: r["N"], default=None)
        choices = {
            "alpha": alpha,
            f"gamma {EULER_STEPS} steps": max((r for r in gammas if r["n_euler"] == EULER_STEPS), key=lambda r: r["N"], default=None),
            "gamma cheapest": min(gammas, key=lambda r: r["mean_cost_success"], default=None),
        }
        for choice, r in choices.items():
            row = {"budget_ms": budget, "choice": choice}
            table.append(row)
            if r is None:
                row["N"] = "none"
                print(f"{budget:>6}  {choice:<16} {'none':>5}")
                continue
            keys = ("N", "n_euler", "median_ms", "success_rate", "success_ci_low", "success_ci_high", "mean_cost_success", "se_cost_success")
            row.update({k: r[k] for k in keys})
            diff_text = "-"
            if alpha is not None and r is not alpha:
                n, diff, se, cheaper = _paired_diff(r["episodes"], alpha["episodes"])
                row.update({"n_paired": n, "diff_alpha": diff, "se_alpha": se, "cheaper_alpha": cheaper})
                diff_text = f"{diff:+.1f} +- {se:.1f}"
            print(
                f"{budget:>6}  {choice:<16} {r['N']:>5} {r['n_euler'] or '-':>7} {r['median_ms']:6.2f} {r['success_rate']:7.1%} "
                f"{r['mean_cost_success']:8.1f} +- {r['se_cost_success']:4.1f} {diff_text:>16}"
            )
    fields = list(dict.fromkeys(k for r in table for k in r))
    _write_rows([{k: r.get(k) for k in fields} for r in table], E4_BUDGET_CSV)


def report_offline(rows: list[dict[str, Any]]) -> None:
    """Break-even price of a rollout and the steps that repay data collection and training; writes E4_OFFLINE_CSV"""
    gamma = _pick(rows, "gamma", BREAK_EVEN_N, EULER_STEPS)
    _, c = fit_alpha(rows)
    train_s = float(get_policy(FLOW_CHECKPOINT).info["settings"]["train_seconds"])
    offline_s = COLLECT_SECONDS + train_s
    row = {
        "gamma_N": gamma["N"], "n_euler": gamma["n_euler"], "gamma_ms": gamma["median_ms"], "policy_ms": gamma["policy_ms"],
        "alpha_N": None, "diff_ag": None, "se_ag": None, "alpha_ms": None, "c_star_us": None, "c_fit_us": 1e3 * c,
        "collect_s": COLLECT_SECONDS, "train_s": train_s, "offline_s": offline_s,
        "saved_ms": None, "repay_steps": None, "repay_hours_10hz": None,
    }

    print(f"\nbreak-even against gamma N = {gamma['N']}, {gamma['n_euler']} Euler steps ({gamma['median_ms']:.2f} ms)")
    match = None
    for alpha in sorted((r for r in rows if r["controller"] == "alpha"), key=lambda r: r["N"]):
        _, diff, se, _ = _paired_diff(alpha["episodes"], gamma["episodes"])
        print(f"  alpha N = {alpha['N']:>4}: paired cost alpha - gamma {diff:+7.1f} +- {se:.1f}")
        if diff <= se:
            match = alpha
            row.update({"alpha_N": alpha["N"], "diff_ag": diff, "se_ag": se, "alpha_ms": alpha["median_ms"]})
            break
    print(f"offline cost: {COLLECT_SECONDS:.0f} s of data collection + {train_s:.0f} s of training = {offline_s:.0f} s")
    if match is None:
        print("no alpha N matches gamma's cost: no break-even price and no repayment time")
    elif match["N"] <= gamma["N"]:
        print(f"alpha already matches gamma at N = {match['N']}: gamma saves no rollouts, so there is no break-even price")
    else:
        c_star = gamma["policy_ms"] / (match["N"] - gamma["N"])
        saved = match["median_ms"] - gamma["median_ms"]
        row.update({"c_star_us": 1e3 * c_star, "saved_ms": saved})
        print(f"alpha N = {match['N']} matches it: c* = {1e3 * c_star:.2f} us per rollout, fitted c = {1e3 * c:.2f} us")
        if saved > 0:
            steps = 1e3 * offline_s / saved
            row.update({"repay_steps": round(steps), "repay_hours_10hz": steps * DT / 3600})
            print(f"gamma saves {saved:.2f} ms per step: repaid after {steps:.3g} steps, {steps * DT / 3600:.1f} h at {1 / DT:g} Hz")
        else:
            print(f"gamma takes {-saved:.2f} ms per step more than that alpha: the offline cost is never repaid in time")
    _write_rows([row], E4_OFFLINE_CSV)


def _label(ax, r: dict[str, Any], y: float, offset: tuple[int, int]) -> None:
    """Write a point's N next to it, aligned away from the marker"""
    dx, dy = offset
    ax.annotate(
        str(r["N"]), (r["median_ms"], y), xytext=offset, textcoords="offset points", fontsize=7.5, zorder=5,
        ha="center" if dx == 0 else "left" if dx > 0 else "right", va="center" if dy == 0 else "bottom" if dy > 0 else "top",
    )


def plot_pareto(rows: list[dict[str, Any]]) -> None:
    """Success rate and cost of successes against the median time per control step"""
    setup_style()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator, PercentFormatter

    fig, (ax_s, ax_c) = plt.subplots(1, 2, figsize=(3.4 * PANEL_SIZE, 1.5 * PANEL_SIZE), layout="constrained")
    ax_z = ax_c.inset_axes([0.45, 0.36, 0.53, 0.61])  # zoom on the crowded low-cost end
    expert = [r for r in rows if r["controller"] == "expert"]
    series = [  # rows, errorbar style
        ([r for r in rows if r["controller"] == "alpha"], {"color": PALETTE[0], "marker": "o", "linewidth": 1.2, "label": ALPHA_LABEL}),
        (
            [r for r in rows if r["controller"] == "gamma" and r["n_euler"] == EULER_STEPS],
            {"color": PALETTE[2], "marker": "o", "linewidth": 1.2, "label": f"{GAMMA_LABEL}, {EULER_STEPS} Euler steps"},
        ),
    ]
    for n, marker in PARETO_EULER.items():
        style = {"color": PALETTE[2], "marker": marker, "markerfacecolor": "white", "linestyle": "none", "label": rf"($\gamma$), {n} Euler steps"}
        series.append(([r for r in rows if r["controller"] == "gamma" and r["n_euler"] == n], style))
    series.append((expert, {"color": COLOR_REFERENCE, "marker": "*", "markersize": 9, "linestyle": "none", "label": EXPERT_LABEL}))

    for data, style in series:
        style = {"markersize": 4.5, "capsize": 2, "elinewidth": 0.8, "zorder": 3, **style}
        data = sorted(data, key=lambda r: r["N"])
        t = [r["median_ms"] for r in data]
        p = [r["success_rate"] for r in data]
        ci = [[pi - r["success_ci_low"] for pi, r in zip(p, data)], [r["success_ci_high"] - pi for pi, r in zip(p, data)]]
        ax_s.errorbar(t, p, yerr=ci, **style)
        ax_c.errorbar(t, [r["mean_cost_success"] for r in data], yerr=[r["se_cost_success"] for r in data], **style)
        # the error bars are only in the full panel
        ax_z.plot(t, [r["mean_cost_success"] for r in data], **{k: v for k, v in style.items() if k not in ("capsize", "elinewidth")})
        if data[0]["controller"] == "expert":
            continue
        for r in data:
            key, cost = (r["controller"], r["N"], r["n_euler"]), r["mean_cost_success"]
            _label(ax_s, r, r["success_rate"], SUCCESS_LABELS.get(key, LABEL_ABOVE))
            if ZOOM_X[0] < r["median_ms"] < ZOOM_X[1] and ZOOM_Y[0] < cost < ZOOM_Y[1]:
                _label(ax_z, r, cost, ZOOM_LABELS.get(key, LABEL_ABOVE))
            else:
                _label(ax_c, r, cost, LABEL_RIGHT if r["controller"] == "gamma" else LABEL_LEFT)

    for ax in (ax_s, ax_c, ax_z):
        for b in BUDGETS:
            ax.axvline(b, color=COLOR_LINE, linestyle=":", linewidth=1.0, zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(0.6, 40)
        ax.xaxis.set_major_locator(FixedLocator((1, *BUDGETS)))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.xaxis.set_minor_locator(NullLocator())
    ax_z.set_xlim(*ZOOM_X)
    ax_z.set_ylim(*ZOOM_Y)
    ax_z.tick_params(labelsize=7.5)
    ax_z.set_title("zoom, without error bars", fontsize=8, pad=-10, y=1.0)
    ax_c.indicate_inset_zoom(ax_z, edgecolor=COLOR_REFERENCE, linewidth=0.6, alpha=0.5)
    ax_s.set_ylim(top=1.018)
    for ax in (ax_s, ax_c):
        ax.set_xlabel("median ms per control step")
    ax_s.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0, symbol=r"%"))
    ax_s.set_ylabel("success rate")
    ax_s.set_title("(a) success rate, 95% Wilson CI")
    ax_c.set_ylabel("cost of successful episodes")
    ax_c.set_title("(b) mean cost $\\pm$ SE, labels: $N$")
    fig.legend(*ax_s.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save_figure(fig, "e4_pareto", (".png", ".pdf"))


def plot_phases(rows: list[dict[str, Any]]) -> None:
    """Mean time per control step split into policy, rollouts + cost and other"""
    setup_style()
    import matplotlib.pyplot as plt

    names = {"alpha": r"($\alpha$)", "gamma": r"($\gamma$)", "beta": r"($\beta$) policy alone", "expert": EXPERT_LABEL}
    fig, ax = plt.subplots(figsize=(2 * PANEL_SIZE + 0.6, PANEL_SIZE + 0.6), layout="constrained")
    labels = []
    for i, key in enumerate(PHASE_BARS):
        r = _pick(rows, *key)
        left = 0.0
        for column, label, color in PHASES:
            ax.barh(i, r[column], left=left, height=0.7, color=color, edgecolor="white", linewidth=0.6, label=label if i == 0 else None)
            left += r[column]
        ax.annotate(f"{left:.1f}", (left, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
        name = names[key[0]]
        if key[0] in ("alpha", "gamma"):
            name += f" $N$ = {key[1]}"
        if key[2] not in (None, EULER_STEPS):
            name += f", {key[2]} Euler steps"
        labels.append(name)
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.margins(x=0.08)
    ax.set_xlim(left=0.0)
    ax.set_xlabel("mean ms per control step")
    ax.legend(loc="lower right")
    save_figure(fig, "e4_phases", (".png", ".pdf"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experiment E4: Euler steps and time per control step")
    parser.add_argument("--spread", action="store_true", help="spread of the flow chunks for 1, 2, 5 and 10 Euler steps")
    parser.add_argument("--euler", action="store_true", help="beta and gamma with 1, 2 and 5 Euler steps on the test scenes")
    parser.add_argument("--report", action="store_true", help="time against quality from the CSVs and both figures, runs no episode")
    parser.add_argument("--quick", action="store_true", help="one scene and one round, saves nothing")
    parser.add_argument("--threads", type=int, default=1, help="torch threads of the timing run (default 1)")
    args = parser.parse_args()
    if args.spread:
        print_spread()
    elif args.euler:
        run_euler()
        report_euler()
    elif args.report:
        joined = load_joined()
        report_budgets(joined)
        report_offline(joined)
        plot_pareto(joined)
        plot_phases(joined)
    else:
        torch.set_num_threads(args.threads)
        if torch.cuda.is_available():
            print("a CUDA GPU is available; every time below is on the CPU")
        seeds, rounds = (E4_SCENES[:1], 1) if args.quick else (E4_SCENES, E4_ROUNDS)
        rows = run_timing(seeds, rounds, args.threads)
        print_timing(rows)
        if not args.quick:
            save_timing(rows)
