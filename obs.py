"""Observation vector built from state, goal and obstacles"""

import numpy as np

from env import COLOR_REFERENCE, Scene, make_scene, plot_trajectory, save_figure, scene_figure, setup_style

N_NEAREST = 4  # obstacle slots
OBS_DIM = 18  # 4 state + 2 goal + 3 per obstacle slot
OBS_NAMES = ("px", "py", "vx", "vy", "gx", "gy") + tuple(
    f"o{k}{c}" for k in range(1, N_NEAREST + 1) for c in ("x", "y", "r")
)


def encode_obs(state: np.ndarray, scene: Scene) -> np.ndarray:
    """[18] float32: state [px, py, vx, vy], goal - p, then the N_NEAREST obstacles by edge distance as (c - p, r)"""
    x = np.asarray(state, dtype=np.float64)
    p = x[:2]
    rel = scene.obstacles[:, :2] - p  # [M, 2] centers relative to p
    radius = scene.obstacles[:, 2]
    edge_dist = np.linalg.norm(rel, axis=1) - radius  # < 0 inside an obstacle
    order = np.argsort(edge_dist, kind="stable")[:N_NEAREST]
    if len(order) < N_NEAREST:  # pad with copies of the farthest real obstacle
        order = np.concatenate([order, np.full(N_NEAREST - len(order), order[-1])])
    slots = np.concatenate([rel[order], radius[order, None]], axis=1)  # [N_NEAREST, 3]
    return np.concatenate([x, scene.goal - p, slots.ravel()]).astype(np.float32)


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
