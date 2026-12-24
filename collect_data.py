"""Roll out the expert MPPI on random scenes and save demonstrations"""

import argparse
import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch

from controllers import Controller, make_expert
from env import (
    CMAP_DENSITY,
    DATA_DIR,
    E6_TRAIN_SEEDS,
    PALETTE,
    PANEL_SIZE,
    XLABEL,
    YLABEL,
    TICK_STEP,
    TRAIN_SEEDS,
    U_MAX,
    WORLD,
    Scene,
    make_scene,
    mark_collision,
    plot_scene,
    plot_trajectory,
    rollout,
    run_episode,
    save_figure,
    setup_style,
    symmetric_scene,
)
from env_unicycle import UNICYCLE, GapScene, make_gap_scene, plot_heading
from obs import OBS_NAMES, encode_obs

CHECK_EPISODES = 3  # --check: episodes on the first training seeds
CHECK_PLAN_EVERY = 8  # --check: draw every 8th stored plan
PROGRESS_EVERY = 50  # episodes between progress lines
STD_FLOOR = 1e-6  # lower bound of obs_std
WALL_CLOSE = 0.15  # m, --inspect: states closer than this to the border are counted
SATURATED = 0.95  # --inspect: |act / act_scale| above this counts as at the control limit
HIST_BINS = 50  # --inspect: bins per axis of the position histogram


@dataclass(frozen=True)
class DemoEnv:
    """What the demonstrations of one robot depend on"""

    seeds: range
    make: Callable[[int], Scene]
    act_scale: float | tuple[float, float]  # input limits
    route: str  # name of the per-episode route: "side" or "gap"
    out: str  # default file under DATA_DIR
    check_figure: str  # figure of --check


ENVS = {  # --env choices
    "double_integrator": DemoEnv(TRAIN_SEEDS, make_scene, U_MAX, "side", "demos.npz", "demo_chunks"),
    "unicycle": DemoEnv(E6_TRAIN_SEEDS, make_gap_scene, UNICYCLE.u_max, "gap", "demos_unicycle.npz", "demo_chunks_unicycle"),
}


def passing_side(traj: np.ndarray, scene: Scene) -> int:
    """+1 if the path passes left of obstacle 0 (seen from the start), -1 if right, at its point closest to the center"""
    c = scene.obstacles[0, :2]
    p = traj[np.argmin(np.linalg.norm(traj[:, :2] - c, axis=1)), :2]
    d, q = scene.goal - scene.start, p - c
    cross = d[0] * q[1] - d[1] * q[0]  # (goal - start) x (p - c)
    return 1 if cross > 0 else -1


def passed_gap(traj: np.ndarray, scene: GapScene) -> int:
    """Index in scene.gaps of the gap of the last crossing of the wall's center line, -1 if the path never crosses it"""
    gaps = np.array(scene.gaps)
    s = traj[:, scene.axis] - gaps[0, scene.axis]  # signed distance to the wall's center line
    crossings = np.flatnonzero((s[:-1] > 0) != (s[1:] > 0))
    if len(crossings) == 0:
        return -1
    k = crossings[-1]
    along = traj[k : k + 2, 1 - scene.axis]
    crossing = along[0] + (along[1] - along[0]) * s[k] / (s[k] - s[k + 1])
    return int(np.argmin(np.abs(gaps[:, 1 - scene.axis] - crossing)))


class Recorder:
    """Wraps a controller; stores the observation, state and full pre-shift plan at every act call"""

    def __init__(self, inner: Controller) -> None:
        self.inner = inner
        self.scene: Scene | None = None
        self.obs: list[np.ndarray] = []
        self.states: list[np.ndarray] = []
        self.plans: list[np.ndarray] = []

    @property
    def debug(self) -> dict:
        return getattr(self.inner, "debug", {})

    def reset(self, scene: Scene) -> None:
        self.inner.reset(scene)
        self.scene = scene
        self.obs, self.states, self.plans = [], [], []

    def act(self, state: np.ndarray) -> np.ndarray:
        obs = encode_obs(state, self.scene)
        u = self.inner.act(state)
        self.obs.append(obs)
        self.states.append(np.array(state, dtype=np.float32))
        self.plans.append(self.inner.debug["plan"].detach().cpu().numpy().astype(np.float32))  # [H, 2], before the shift
        return u


def collect_episode(scene: Scene, seed: int) -> dict[str, Any]:
    """One recorded expert episode: obs [T, obs_dim], act [T, H, 2], state [T, 4], outcome, steps and route

    The route is the passing side of obstacle 0, or for a GapScene the index of the gap passed
    """
    rec = Recorder(make_expert(seed=seed))
    r = run_episode(rec, scene)
    return {
        "obs": np.stack(rec.obs),
        "act": np.stack(rec.plans),
        "state": np.stack(rec.states),
        "outcome": "success" if r["success"] else "collision" if r["collision"] else "timeout",
        "steps": r["steps"],
        "route": (passed_gap if isinstance(scene, GapScene) else passing_side)(r["trajectory"], scene),
        "inputs": r["inputs"],  # [T, 2] executed, for checks only
        "trajectory": r["trajectory"],  # [T+1, 4], for checks only
    }


def check_collection(env: DemoEnv) -> None:
    """Record CHECK_EPISODES expert episodes on the first training seeds, verify the stored plans and plot one"""
    episodes = []
    for seed in env.seeds[:CHECK_EPISODES]:
        scene = env.make(seed)
        t0 = time.perf_counter()
        ep = collect_episode(scene, seed)
        sec = time.perf_counter() - t0
        max_diff = float(np.abs(ep["act"][:, 0] - ep["inputs"]).max())
        route = f"side {ep['route']:+d}" if env.route == "side" else f"gap {ep['route']} (gaps: {len(scene.gaps)})"
        print(
            f"seed {seed}: {ep['outcome']:<9} steps {ep['steps']:3d}  {route}  {sec:5.2f} s  "
            f"obs {ep['obs'].shape} {ep['obs'].dtype}  act {ep['act'].shape} {ep['act'].dtype}  "
            f"state {ep['state'].shape} {ep['state'].dtype}  max |act[:, 0] - input| = {max_diff:.1e}"
        )
        episodes.append((scene, ep))

    import matplotlib.pyplot as plt

    scene, ep = episodes[0]
    setup_style()
    fig, ax = plt.subplots(figsize=(PANEL_SIZE + 0.4, PANEL_SIZE + 0.4), layout="constrained")
    plot_scene(ax, scene)
    if isinstance(scene, GapScene):
        plot_heading(ax, scene)
    for t in range(0, ep["steps"], CHECK_PLAN_EVERY):
        X_plan = rollout(torch.as_tensor(ep["state"][t]), torch.as_tensor(ep["act"][t])[None], scene.robot.step)[0]
        plot_trajectory(ax, X_plan, color=PALETTE[2], linewidth=0.8, zorder=4.5, label="stored plan")
        ax.plot(*ep["state"][t, :2], "o", markersize=2.5, color=PALETTE[2], zorder=5)
    plot_trajectory(ax, ep["trajectory"], linewidth=1.5, zorder=4, label="executed path")
    handles, labels = ax.get_legend_handles_labels()
    keep = {lab: h for h, lab in zip(handles, labels) if lab in ("executed path", "stored plan")}
    ax.legend(keep.values(), keep.keys(), loc="best" if isinstance(scene, GapScene) else "upper left")
    ax.set_title(f"seed {scene.seed}, every {CHECK_PLAN_EVERY}th stored plan")
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(YLABEL)
    save_figure(fig, env.check_figure)


def collect(env: DemoEnv, n_episodes: int, out: str) -> None:
    """Expert episodes on the first n_episodes training seeds; keep the successful ones and save them to DATA_DIR/out"""
    kept: list[dict[str, Any]] = []
    seeds: list[int] = []
    failures = {"collision": [], "timeout": []}
    t0 = time.perf_counter()
    for k, seed in enumerate(env.seeds[:n_episodes], start=1):
        ep = collect_episode(env.make(seed), seed)
        if ep["outcome"] == "success":
            kept.append(ep)
            seeds.append(seed)
        else:
            failures[ep["outcome"]].append(seed)
        if k % PROGRESS_EVERY == 0 or k == n_episodes:
            elapsed = time.perf_counter() - t0
            eta = elapsed / k * (n_episodes - k)
            print(f"{k:5d}/{n_episodes} episodes, {len(kept)} kept, elapsed {elapsed / 60:5.1f} min, ETA {eta / 60:5.1f} min")

    for kind, bad in failures.items():
        print(f"dropped {len(bad)} {kind}{'s' if len(bad) != 1 else ''}" + (f": seeds {bad}" if bad else ""))
    if not kept:
        raise RuntimeError("no successful episode to save")

    obs = np.concatenate([ep["obs"] for ep in kept])  # [M, obs_dim]
    act = np.concatenate([ep["act"] for ep in kept])  # [M, H, 2], input units
    state = np.concatenate([ep["state"] for ep in kept])  # [M, 4]
    episode = np.concatenate([np.full(ep["steps"], e, dtype=np.int32) for e, ep in enumerate(kept)])  # index into [E]
    step = np.concatenate([np.arange(ep["steps"], dtype=np.int32) for ep in kept])
    obs64 = obs.astype(np.float64)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / out
    np.savez_compressed(
        path,
        obs=obs, act=act, state=state, episode=episode, step=step,
        scene_seed=np.array(seeds, dtype=np.int32),
        **{env.route: np.array([ep["route"] for ep in kept], dtype=np.int32)},
        steps=np.array([ep["steps"] for ep in kept], dtype=np.int32),
        obs_mean=obs64.mean(axis=0).astype(np.float32),
        obs_std=np.maximum(obs64.std(axis=0), STD_FLOOR).astype(np.float32),
        act_scale=np.asarray(env.act_scale, dtype=np.float32),
    )
    routes = np.array([ep["route"] for ep in kept])
    if env.route == "side":
        route_text = f"left {int((routes > 0).sum())} / right {int((routes < 0).sum())}"
    else:
        route_text = f"gap 0 {int((routes == 0).sum())} / gap 1 {int((routes == 1).sum())}"
    print(
        f"saved {path} ({path.stat().st_size / 1e6:.1f} MB): {len(kept)} episodes, {len(obs)} pairs, "
        f"obs {obs.shape}, act {act.shape}, max |act| {np.abs(act).max():.3f}, "
        f"{route_text}, {(time.perf_counter() - t0) / 60:.1f} min"
    )


def inspect(out: str) -> None:
    """Print dataset statistics and save results/demos_overview.png (positions, action values, |a| per chunk position)"""
    d = np.load(DATA_DIR / out)
    obs, act, state, steps, side = d["obs"], d["act"], d["state"], d["steps"], d["side"]
    M, E = len(obs), len(steps)
    print(f"{out}: M = {M} pairs, E = {E} episodes, steps per episode mean {steps.mean():.1f}, min {steps.min()}, max {steps.max()}")

    n_left = int((side > 0).sum())
    half_range = 1.96 * math.sqrt(E) / 2
    print(f"passing side: left {n_left}, right {E - n_left}; fair-coin 95% range {E / 2 - half_range:.0f}-{E / 2 + half_range:.0f}")

    print(f"{'name':>5} {'mean':>8} {'std':>8}")
    for name, m, s_ in zip(OBS_NAMES, d["obs_mean"], d["obs_std"]):
        print(f"{name:>5} {m:8.3f} {s_:8.3f}")

    p = state[:, :2]
    wall_gap = np.minimum(p.min(axis=1), WORLD - p.max(axis=1))
    speed = np.linalg.norm(state[:, 2:], axis=1)
    print(f"states closer than {WALL_CLOSE} m to the border: {np.mean(wall_gap < WALL_CLOSE):.2%}; largest speed {speed.max():.2f} m/s")

    a_norm = act / d["act_scale"]
    sat = np.abs(a_norm) > SATURATED
    print(
        f"|act / act_scale| > {SATURATED}: {sat.mean():.1%} of all values "
        f"(x {sat[..., 0].mean():.1%}, y {sat[..., 1].mean():.1%}; chunk position 0 {sat[:, 0].mean():.1%}, 15 {sat[:, -1].mean():.1%})"
    )
    mean_abs = np.abs(act).mean(axis=0)  # [H, 2], m/s^2
    print("mean |a| per chunk position (m/s^2), x: " + " ".join(f"{v:.2f}" for v in mean_abs[:, 0]))
    print("                                    y: " + " ".join(f"{v:.2f}" for v in mean_abs[:, 1]))

    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    setup_style()
    fig, (ax_p, ax_a, ax_k) = plt.subplots(1, 3, figsize=(3 * PANEL_SIZE + 0.6, PANEL_SIZE), layout="constrained")

    edges = np.linspace(0.0, WORLD, HIST_BINS + 1)
    *_, img = ax_p.hist2d(p[:, 0], p[:, 1], bins=[edges, edges], cmap=CMAP_DENSITY, norm=LogNorm(), cmin=1)
    fig.colorbar(img, ax=ax_p, label="stored states per bin")
    ax_p.set_aspect("equal")
    ticks = np.arange(0.0, WORLD + TICK_STEP / 2, TICK_STEP)
    ax_p.set_xticks(ticks)
    ax_p.set_yticks(ticks)
    ax_p.set_xlabel(XLABEL)
    ax_p.set_ylabel(YLABEL)
    ax_p.set_title(f"(a) stored positions ({M} states)")

    ax_a.hist(a_norm.ravel(), bins=np.linspace(-1.0, 1.0, 41), color=PALETTE[0])
    ax_a.set_yscale("log")
    ax_a.set_xlabel(r"normalized action $a / u_{\max}$")
    ax_a.set_ylabel("count")
    ax_a.set_title(f"(b) action values, {sat.mean():.0%} beyond $\\pm${SATURATED}")

    k = np.arange(act.shape[1])
    ax_k.plot(k, mean_abs[:, 0], "o-", color=PALETTE[0], markersize=3, label="$a_x$")
    ax_k.plot(k, mean_abs[:, 1], "o-", color=PALETTE[2], markersize=3, label="$a_y$")
    ax_k.set_ylim(bottom=0.0)
    ax_k.set_xlabel("chunk position $k$")
    ax_k.set_ylabel(r"mean $|a_k|$ (m/s$^2$)")
    ax_k.set_title(r"(c) mean $|a_k|$ along the plan")
    ax_k.legend(loc="upper right")
    save_figure(fig, "demos_overview")


def binomial_two_sided(k: int, n: int) -> float:
    """Exact two-sided p-value of k successes in n trials under p = 1/2"""
    tail = sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2**n
    return min(1.0, 2 * tail)


def symmetric_check(n_seeds: int = 20) -> tuple[int, int]:
    """Expert on the mirror-symmetric scene for seeds 0..n_seeds-1; count the passing sides and plot the paths"""
    scene = symmetric_scene()
    runs = []
    for k in range(n_seeds):
        r = run_episode(make_expert(seed=k), scene)
        outcome = "success" if r["success"] else "collision" if r["collision"] else "timeout"
        side = passing_side(r["trajectory"], scene)
        runs.append((r, side))
        print(f"seed {k:2d}: {outcome:<9} steps {r['steps']:3d}  side {'left' if side > 0 else 'right'}")
    n_left = sum(side > 0 for _, side in runs)
    n_right = n_seeds - n_left
    print(f"left {n_left}, right {n_right}; two-sided binomial p (fair 1/2) = {binomial_two_sided(n_left, n_seeds):.3f}")

    import matplotlib.pyplot as plt

    setup_style()
    fig, ax = plt.subplots(figsize=(PANEL_SIZE + 0.4, PANEL_SIZE + 0.4), layout="constrained")
    plot_scene(ax, scene)
    for r, side in runs:
        label = f"left ({n_left})" if side > 0 else f"right ({n_right})"
        plot_trajectory(ax, r["trajectory"], color=PALETTE[0] if side > 0 else PALETTE[2], linewidth=1.0, alpha=0.8, label=label)
        if r["collision"]:
            mark_collision(ax, r["trajectory"][-1])
    handles, labels = ax.get_legend_handles_labels()
    keep = {lab: h for h, lab in zip(handles, labels) if lab.startswith(("left", "right"))}
    ax.legend(keep.values(), keep.keys(), loc="upper left")
    ax.set_title(f"expert, symmetric scene, seeds 0-{n_seeds - 1}")
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(YLABEL)
    save_figure(fig, "expert_symmetric")
    return n_left, n_right


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect expert demonstrations")
    parser.add_argument("--env", choices=list(ENVS), default="double_integrator", help="robot and its training scenes")
    parser.add_argument("--symmetric", action="store_true", help="passing-side check of the expert on the symmetric scene")
    parser.add_argument("--check", action="store_true", help=f"record {CHECK_EPISODES} episodes and check the stored plans")
    parser.add_argument("--inspect", action="store_true", help="statistics and overview figure of data/<out>")
    parser.add_argument("--episodes", type=int, default=1000, help="first n training seeds (default all 1000)")
    parser.add_argument("--out", default=None, help="file name under data/ (default demos.npz, unicycle: demos_unicycle.npz)")
    args = parser.parse_args()
    env = ENVS[args.env]
    out = env.out if args.out is None else args.out
    if args.env != "double_integrator" and (args.symmetric or args.inspect):
        parser.error("--symmetric and --inspect are for the double integrator only")

    if args.symmetric:
        symmetric_check()
    elif args.check:
        check_collection(env)
    elif args.inspect:
        inspect(out)
    else:
        if not 1 <= args.episodes <= len(env.seeds):
            parser.error(f"--episodes must be in 1-{len(env.seeds)}")
        collect(env, args.episodes, out)
