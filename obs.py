"""Observation vector built from state, goal and obstacles"""

import numpy as np
import torch

from env import COLOR_REFERENCE, Scene, core_offset, make_scene, plot_trajectory, save_figure, scene_figure, setup_style
from env_unicycle import UNICYCLE, E6_TEST_SEEDS, GapScene, make_gap_scene, rotate_gap_scene

N_NEAREST = 4  # obstacle slots
OBS_DIM = 18  # 4 state + 2 goal + 3 per obstacle slot
OBS_NAMES = ("px", "py", "vx", "vy", "gx", "gy") + tuple(
    f"o{k}{c}" for k in range(1, N_NEAREST + 1) for c in ("x", "y", "r")
)
UNICYCLE_OBS_DIM = 17  # speed + 2 goal + 2 descent direction + 3 per obstacle slot
UNICYCLE_OBS_NAMES = ("v", "gx", "gy", "dx", "dy") + OBS_NAMES[6:]


def _nearest(edge_dist: np.ndarray) -> np.ndarray:
    """[N_NEAREST] indices of the nearest obstacles, nearest first"""
    order = np.argsort(edge_dist, kind="stable")[:N_NEAREST]
    if len(order) < N_NEAREST:  # pad with copies of the farthest real obstacle
        order = np.concatenate([order, np.full(N_NEAREST - len(order), order[-1])])
    return order


def encode_unicycle(state: np.ndarray, scene: GapScene) -> np.ndarray:
    """[17] float32 of a state [px, py, theta, v]: v, then in the robot frame (x forward, y left) goal - p, the distance
    map's descent direction at p and, for the N_NEAREST obstacles by edge distance, (nearest point of the core box - p, r)
    """
    x = np.asarray(state, dtype=np.float64)
    p, theta, v = x[:2], x[2], x[3]
    centers, radius, half = scene.obstacles[:, :2], scene.obstacles[:, 2], scene.obstacles[:, 3:]
    core = np.clip(p, centers - half, centers + half) - p  # [M, 2], 0 inside the core box
    order = _nearest(np.linalg.norm(core, axis=1) - radius)
    descent = scene.distance_map.descent(torch.as_tensor(p, dtype=torch.float32)).numpy()

    to_world = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])  # columns: forward, left
    vectors = np.vstack([scene.goal - p, descent, core[order]]) @ to_world  # rows times R = R^T applied to each vector
    slots = np.column_stack([vectors[2:], radius[order]])  # [N_NEAREST, 3]
    return np.concatenate([[v], vectors[0], vectors[1], slots.ravel()]).astype(np.float32)


def encode_obs(state: np.ndarray, scene: Scene) -> np.ndarray:
    """[18] float32: state [px, py, vx, vy], goal - p, then the N_NEAREST obstacles by edge distance as (c - p, r);
    encode_unicycle for the unicycle
    """
    if scene.robot.name == UNICYCLE.name:  # by name: env_unicycle run as a script has its own copy of UNICYCLE
        return encode_unicycle(state, scene)
    x = np.asarray(state, dtype=np.float64)
    p = x[:2]
    rel = scene.obstacles[:, :2] - p  # [M, 2] centers relative to p
    radius = scene.obstacles[:, 2]
    edge_dist = np.linalg.norm(core_offset(p, scene.obstacles), axis=1) - radius  # < 0 inside an obstacle
    order = _nearest(edge_dist)
    slots = np.concatenate([rel[order], radius[order, None]], axis=1)  # [N_NEAREST, 3]
    return np.concatenate([x, scene.goal - p, slots.ravel()]).astype(np.float32)


def check_unicycle() -> None:
    """The unicycle observation of the first E6 test scene at its start, and of the same scene turned by 90 degrees"""
    scene = make_gap_scene(E6_TEST_SEEDS[0])
    turned = rotate_gap_scene(scene)
    obs, obs_turned = (encode_obs(sc.initial_state(), sc) for sc in (scene, turned))
    print(f"\nunicycle, scene {scene.seed} at its start and turned by 90 degrees, UNICYCLE_OBS_DIM = {UNICYCLE_OBS_DIM}")
    for name, a, b in zip(UNICYCLE_OBS_NAMES, obs, obs_turned, strict=True):
        print(f"  {name:>3} {a:8.3f} {b:8.3f}")
    print(f"largest difference: {np.abs(obs - obs_turned).max():.1e}")


def _plot_slots(ax, scene: Scene, obs: np.ndarray) -> None:
    """Line from the start to each encoded obstacle center, decoded from obs, labeled with its slot numbers"""
    start = obs[:2]
    centers: dict[tuple[float, float], list[int]] = {}
    for k in range(N_NEAREST):
        c = start + obs[6 + 3 * k : 8 + 3 * k]
        centers.setdefault((round(float(c[0]), 4), round(float(c[1]), 4)), []).append(k + 1)
    for (cx, cy), slots in centers.items():
        plot_trajectory(ax, np.array([start, [cx, cy]]), color=COLOR_REFERENCE, linewidth=0.9, linestyle="--", zorder=4)
        ax.text(
            cx, cy, ", ".join(str(s) for s in slots), ha="center", va="center", fontsize=9, zorder=6,
            bbox={"boxstyle": "square,pad=0.2", "facecolor": "white", "edgecolor": "black", "linewidth": 0.6},
        )


if __name__ == "__main__":
    scene0 = make_scene(0)
    obs0 = encode_obs(np.r_[scene0.start, 0.0, 0.0], scene0)
    print(f"scene 0 at its start state, {len(scene0.obstacles)} obstacles, OBS_DIM = {OBS_DIM}")
    for name, v in zip(OBS_NAMES, obs0):
        print(f"  {name:>3} {v:8.3f}")

    def _orders_differ(scene: Scene) -> bool:
        d = np.linalg.norm(scene.obstacles[:, :2] - scene.start, axis=1)
        return not np.array_equal(np.argsort(d), np.argsort(d - scene.obstacles[:, 2]))

    # Scene 0 has 3 obstacles (padding); the second panel is the first 5-obstacle scene where edge and center order differ
    seed5 = next(s for s in range(10_000) if len(make_scene(s).obstacles) == 5 and _orders_differ(make_scene(s)))
    scenes = [scene0, make_scene(seed5)]
    titles = [f"seed 0, {len(scene0.obstacles)} obstacles", f"seed {seed5}, 5 obstacles"]
    print(f"second panel: seed {seed5}, 5 obstacles, edge order differs from center order")

    setup_style()
    fig, axes = scene_figure(scenes, titles)
    for ax, scene in zip(axes, scenes):
        _plot_slots(ax, scene, encode_obs(np.r_[scene.start, 0.0, 0.0], scene))
    save_figure(fig, "obs_check")

    check_unicycle()
