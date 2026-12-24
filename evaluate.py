"""Run controllers on test scenes and report success rate, cost and collisions"""

import argparse
import csv
import math
import time
from functools import partial
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from controllers import CONTROLLERS, N_ANNEAL, Controller, PolicyController
from cost import step_cost
from env import RESULTS_DIR, TEST_SEEDS, TRAIN_SEEDS, TUNE_SEEDS, WORLD, Scene, core_offset, make_scene, run_episode, scene_to_torch, setup_style
from flow_policy import FlowPolicy
from mppi import MPPIConfig
from obs import encode_obs

Z_95 = 1.96  # standard normal quantile for a two-sided 95% interval
EVAL_DIR = RESULTS_DIR / "eval"  # per-episode CSVs, one per run
SUMMARY_CSV = RESULTS_DIR / "eval_summary.csv"  # one row per run
REPLAY_DIR = RESULTS_DIR / "replay"  # GIF and last-frames PNG per replayed episode
REPLAY_LAST = 10  # frames in the PNG strip: the last 9 control steps and the outcome
REPLAY_CHUNKS = 16  # extra flow chunks drawn per GIF frame
REPLAY_CHUNK_SEED = 1  # their generator, separate from the controller's


SEED_SETS = {"test": TEST_SEEDS, "tune": TUNE_SEEDS}  # --seeds choices
N_CONTROLLERS = ("alpha", "gamma", "dial", "dial_gamma")  # controllers that take --N
ANNEAL_CONTROLLERS = ("dial", "dial_gamma")  # controllers that take --anneal

REGRESSION_SCENES = 20  # --regression: first test scenes
REGRESSION_RUNS = (  # --regression: controller, parameters, stored per-episode CSV
    ("alpha", {"N": 64}, EVAL_DIR / "alpha_N64.csv"),
    ("gamma", {"N": 64}, EVAL_DIR / "gamma_N64.csv"),
    ("beta", {}, EVAL_DIR / "beta.csv"),
    ("expert", {}, EVAL_DIR / "expert.csv"),
    ("dial", {"N": 64, "n_anneal": 2}, RESULTS_DIR / "e5" / "dial_N64_I2.csv"),
)


def test_scenes() -> list[Scene]:
    """The fixed test set, one scene per seed in TEST_SEEDS"""
    return [make_scene(s) for s in TEST_SEEDS]


def outcome(r: dict[str, Any]) -> str:
    return "success" if r["success"] else "collision" if r["collision"] else "timeout"


def collision_hit(r: dict[str, Any], scene: Scene) -> str:
    """Index of the obstacle whose edge the final position is inside, "wall" if it left the world, "" without a collision"""
    if not r["collision"]:
        return ""
    p = r["trajectory"][-1, :2]
    inside = np.nonzero((core_offset(p, scene.obstacles) ** 2).sum(axis=1) < scene.obstacles[:, 2] ** 2)[0]  # as in_collision
    return str(int(inside[0])) if len(inside) else "wall"


def episode_cost(r: dict[str, Any], scene: Scene) -> float:
    """step_cost summed over the executed path, pairing u_t with x_{t+1}"""
    st = scene_to_torch(scene)
    p = torch.as_tensor(r["trajectory"][1:, :2])
    u = torch.as_tensor(r["inputs"])
    return step_cost(p, u, st.goal, st.obstacles, st.dist).sum().item()


def evaluate(make: Callable[..., Controller], scenes: list[Scene], name: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    """One closed-loop episode per scene, each with a fresh controller seeded by the scene seed"""
    rows = []
    for scene in scenes:
        controller = make(seed=scene.seed)
        r = run_episode(controller, scene)
        rows.append(
            {
                "controller": name,
                **params,
                "scene_seed": scene.seed,
                "outcome": outcome(r),
                "hit": collision_hit(r, scene),  # obstacle index or "wall"; empty without a collision
                "steps": r["steps"],
                "cost": episode_cost(r, scene),
                "mean_ess": r["mean_ess"],  # None if the controller reports no ESS
                "w_policy": getattr(controller, "mean_w_policy", None),  # guided MPPI only, else empty
                "ms_per_step": r["ms_per_step"],
            }
        )
    return rows


def wilson(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k / n"""
    # Wilson 1927
    if n == 0:
        return math.nan, math.nan
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _mean_se(x: list[float]) -> tuple[float, float]:
    """Mean and standard error of the mean (nan when undefined)"""
    if not x:
        return math.nan, math.nan
    a = np.asarray(x, dtype=float)
    se = a.std(ddof=1) / math.sqrt(len(a)) if len(a) > 1 else math.nan
    return float(a.mean()), float(se)


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Rates with a Wilson interval, cost and steps over successes, step-weighted ESS and time per step"""
    n = len(rows)
    counts = {o: sum(r["outcome"] == o for r in rows) for o in ("success", "collision", "timeout")}
    ok = [r for r in rows if r["outcome"] == "success"]
    lo, hi = wilson(counts["success"], n)
    cost, cost_se = _mean_se([r["cost"] for r in ok])
    steps, steps_se = _mean_se([r["steps"] for r in ok])
    with_ess = [r for r in rows if r["mean_ess"] is not None]
    ess_steps = sum(r["steps"] for r in with_ess)
    total_steps = sum(r["steps"] for r in rows)
    return {
        "n": n,
        "success_rate": counts["success"] / n,
        "success_ci_low": lo,
        "success_ci_high": hi,
        "collision_rate": counts["collision"] / n,
        "timeout_rate": counts["timeout"] / n,
        "mean_cost_success": cost,
        "se_cost_success": cost_se,
        "mean_steps_success": steps,
        "se_steps_success": steps_se,
        "mean_ess": sum(r["mean_ess"] * r["steps"] for r in with_ess) / ess_steps if ess_steps else math.nan,
        "ms_per_step": sum(r["ms_per_step"] * r["steps"] for r in rows) / total_steps,
    }


def format_summary(name: str, s: dict[str, float]) -> str:
    return "\n".join(
        [
            f"{name}: {s['n']} episodes",
            f"  success    {s['success_rate']:6.1%}  (95% Wilson CI {s['success_ci_low']:.1%} - {s['success_ci_high']:.1%})",
            f"  collision  {s['collision_rate']:6.1%}",
            f"  timeout    {s['timeout_rate']:6.1%}",
            f"  cost       {s['mean_cost_success']:8.1f} +- {s['se_cost_success']:.1f}  (successes, mean +- SE)",
            f"  steps      {s['mean_steps_success']:8.1f} +- {s['se_steps_success']:.1f}  (successes, mean +- SE)",
            f"  mean ESS   {s['mean_ess']:8.1f}",
            f"  time       {s['ms_per_step']:8.2f} ms/step",
        ]
    )


def _hit_order(hit: str) -> tuple[int, int]:
    return (0, 0) if hit == "wall" else (1, int(hit))


def print_collisions(rows: list[dict[str, Any]]) -> None:
    """Collisions grouped by hit (wall, obstacle 0, obstacle 1, ...) with the median step at which they happen"""
    hits = [r for r in rows if r["hit"]]
    print(f"collisions by hit: {len(hits)} of {len(rows)} episodes")
    for h in sorted({r["hit"] for r in hits}, key=_hit_order):
        steps = [r["steps"] for r in hits if r["hit"] == h]
        name = "wall" if h == "wall" else f"obstacle {h}"
        print(f"  {name:<11} {len(steps):3d}  median step {np.median(steps):g}")


def _fmt(v: Any) -> Any:
    return round(v, 4) if isinstance(v, float) else v


def save_run(rows: list[dict[str, Any]], run_name: str) -> dict[str, float]:
    """Write the episodes to EVAL_DIR/<run_name>.csv and replace or append the run's row in SUMMARY_CSV"""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    episodes_csv = EVAL_DIR / f"{run_name}.csv"
    with episodes_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: _fmt(v) for k, v in r.items()} for r in rows)

    summary = summarize(rows)
    new_row = {"run": run_name, **{k: _fmt(v) for k, v in summary.items()}}
    table, fields = [], list(new_row)
    if SUMMARY_CSV.exists():
        with SUMMARY_CSV.open(newline="") as f:
            reader = csv.DictReader(f)
            table = list(reader)
            fields = list(reader.fieldnames or []) + [k for k in new_row if k not in (reader.fieldnames or [])]
    names = [r["run"] for r in table]
    if run_name in names:
        table[names.index(run_name)] = new_row  # keep the run's position
    else:
        table.append(new_row)
    with SUMMARY_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(table)
    print(f"saved {episodes_csv} and {run_name} in {SUMMARY_CSV}")
    return summary


def regression() -> None:
    """Rerun REGRESSION_RUNS on the first test scenes and compare every episode with its stored row; writes nothing"""
    scenes = [make_scene(s) for s in TEST_SEEDS[:REGRESSION_SCENES]]
    print(f"{'run':<12} {'equal outcome and steps':>24} {'max |cost - stored|':>20}")
    for name, params, path in REGRESSION_RUNS:
        with path.open(newline="") as f:
            stored = {int(r["scene_seed"]): r for r in csv.DictReader(f)}
        rows = evaluate(partial(CONTROLLERS[name], **params), scenes, name, params)
        pairs = [(r, stored[r["scene_seed"]]) for r in rows]
        n_equal = sum(r["outcome"] == s["outcome"] and r["steps"] == int(s["steps"]) for r, s in pairs)
        max_diff = max(abs(_fmt(r["cost"]) - float(s["cost"])) for r, s in pairs)  # rounded as in the CSV
        print(f"{path.stem:<12} {f'{n_equal} of {len(rows)}':>24} {max_diff:20.4f}")


def print_episode(scene: Scene, r: dict[str, Any]) -> None:
    """Per step: speed, gaps to the nearest obstacle edge and wall, the control and, for MPPI, the ESS (and for guided
    MPPI the policy samples' total weight) of the plan made at x_t
    """
    X, U = r["trajectory"], r["inputs"]
    has_ess = "ess" in r["debug"][0]
    has_wp = "w_policy" in r["debug"][0]
    print(
        f"{'t':>4} {'speed':>6} {'obs gap':>8} {'wall gap':>8} {'ux':>6} {'uy':>6}"
        + (f" {'ESS':>7}" if has_ess else "") + (f" {'w_policy':>8}" if has_wp else "")
    )
    for t, x in enumerate(X):
        p = x[:2]
        obs_gap = float(np.min(np.linalg.norm(core_offset(p, scene.obstacles), axis=1) - scene.obstacles[:, 2]))  # < 0 inside an obstacle
        wall_gap = float(min(p.min(), WORLD - p.max()))
        line = f"{t:4d} {scene.robot.speed(x):6.2f} {obs_gap:8.3f} {wall_gap:8.3f}"
        if t < len(U):
            line += f" {U[t, 0]:6.2f} {U[t, 1]:6.2f}"
            if has_ess:
                line += f" {float(r['debug'][t]['ess']):7.1f}"
            if has_wp:
                line += f" {float(r['debug'][t]['w_policy']):8.3f}"
        print(line)
    hit = collision_hit(r, scene)
    print(f"{outcome(r)} after {r['steps']} steps" + (f" (hit: {'wall' if hit == 'wall' else 'obstacle ' + hit})" if hit else ""))


def replay(
    make: Callable[..., Controller], seed: int, run_name: str, scene: Scene | None = None, out_dir: Path = REPLAY_DIR
) -> dict[str, Any]:
    """Rerun one episode exactly, print it step by step, save a GIF and a PNG of its last frames; returns the recorded episode

    scene replaces make_scene(seed) when given (e.g. an E2 condition); the controller is still seeded with seed
    """
    import imageio.v3 as iio

    from mppi import save_episode_gif

    setup_style()
    scene = make_scene(seed) if scene is None else scene
    controller = make(seed=seed)
    r = run_episode(controller, scene, record=True)
    print_episode(scene, r)
    extra = None
    # beta only: guided MPPI also holds a FlowPolicy but its frames show its own samples
    if isinstance(controller, PolicyController) and isinstance(controller.policy, FlowPolicy):
        policy = controller.policy
        # drawn after the episode from their own generator, so the replayed episode is unchanged
        gen = torch.Generator().manual_seed(REPLAY_CHUNK_SEED)
        extra = [policy.chunks(encode_obs(x, scene), REPLAY_CHUNKS, gen) for x in r["trajectory"][: r["steps"]]]
    frames = save_episode_gif(scene, r, out_dir / f"{run_name}_{seed}.gif", extra)
    png = out_dir / f"{run_name}_{seed}_last{REPLAY_LAST}.png"
    iio.imwrite(png, np.concatenate(frames[-REPLAY_LAST:], axis=1))
    print(f"saved {png}")
    return r


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a controller on the test or tuning scenes")
    parser.add_argument("--controller", choices=sorted(CONTROLLERS), default="alpha")
    parser.add_argument("--N", type=int, default=None, help=f"samples per control step, {', '.join(N_CONTROLLERS)} only (default 256)")
    parser.add_argument(
        "--anneal", type=int, default=None, help=f"annealing iterations, {' and '.join(ANNEAL_CONTROLLERS)} only (default {N_ANNEAL})"
    )
    parser.add_argument("--seeds", choices=sorted(SEED_SETS), default="test", help="scene set (default test)")
    parser.add_argument("--n-scenes", type=int, default=None, help="first n scenes of the set (default all)")
    parser.add_argument("--replay", type=int, default=None, metavar="SEED", help="rerun one scene seed and save a GIF")
    parser.add_argument(
        "--regression", action="store_true",
        help=f"rerun {len(REGRESSION_RUNS)} controllers on the first {REGRESSION_SCENES} test scenes against the stored CSVs, save nothing",
    )
    args = parser.parse_args()
    if args.N is not None and args.controller not in N_CONTROLLERS:
        parser.error(f"--N applies to {', '.join(N_CONTROLLERS)} only")
    if args.anneal is not None and args.controller not in ANNEAL_CONTROLLERS:
        parser.error(f"--anneal applies to {' and '.join(ANNEAL_CONTROLLERS)} only")
    n_max = len(SEED_SETS[args.seeds])
    if args.n_scenes is None:
        args.n_scenes = n_max
    if not 1 <= args.n_scenes <= n_max:
        parser.error(f"--n-scenes must be in 1-{n_max} for --seeds {args.seeds}")
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.regression:
        regression()
        raise SystemExit
    if args.controller in N_CONTROLLERS:
        params = {"N": args.N if args.N is not None else MPPIConfig().N}
        run_name = f"{args.controller}_N{params['N']}"
    else:
        params, run_name = {}, args.controller
    if args.controller in ANNEAL_CONTROLLERS:
        params["n_anneal"] = args.anneal if args.anneal is not None else N_ANNEAL
        run_name += f"_I{params['n_anneal']}"
    if args.seeds != "test":
        run_name += f"_{args.seeds}"  # never replaces a test-set row
    make = partial(CONTROLLERS[args.controller], **params)
    if args.replay is not None:
        replay(make, args.replay, run_name)
        raise SystemExit

    t0 = time.perf_counter()
    scenes = [make_scene(s) for s in SEED_SETS[args.seeds][: args.n_scenes]]
    rows = evaluate(make, scenes, args.controller, params)
    wall = time.perf_counter() - t0
    summary = save_run(rows, run_name)
    print(format_summary(f"{run_name}, first {args.n_scenes} {args.seeds} scenes", summary))
    print_collisions(rows)
    w_policy = [r["w_policy"] for r in rows if r["w_policy"] is not None]
    if w_policy:
        print(f"mean w_policy {np.mean(w_policy):.3f} (mean over {len(w_policy)} episodes)")
    print(f"wall-clock {wall:.1f} s")
    if args.controller == "expert":
        # Data collection: one demonstration episode per training seed, one (observation, chunk) pair per step
        mean_steps = float(np.mean([r["steps"] for r in rows]))
        minutes = len(TRAIN_SEEDS) * mean_steps * summary["ms_per_step"] / 6e4
        print(
            f"data collection estimate: {len(TRAIN_SEEDS)} episodes x {mean_steps:.1f} steps x "
            f"{summary['ms_per_step']:.2f} ms = {minutes:.1f} min, ~{len(TRAIN_SEEDS) * mean_steps:.0f} pairs"
        )
