"""Controllers sharing the reset(scene) and act(state) -> u interface"""

import argparse
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np
import torch

from bc_mse import BC_CHECKPOINT, BCPolicy, load_bc_policy
from env import (
    COLOR_REFERENCE,
    FIGURE_SEEDS,
    PALETTE,
    PANEL_SIZE,
    XLABEL,
    YLABEL,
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
from flow_policy import FLOW_CHECKPOINT, FlowPolicy, load_policy
from mppi import EXPERT_CONFIG, MPPI, MPPIConfig
from obs import encode_obs

MODES_CHUNKS = 50  # --modes, panel (a): flow chunks from the start observation
MODES_SEED = 0  # --modes, panel (a): their generator
MODES_RUNS = 20  # --modes, panel (b): beta seeds 0..MODES_RUNS-1


class Controller(Protocol):
    def reset(self, scene: Scene) -> None:
        """Prepare for a new episode in scene"""
        ...

    def act(self, state: np.ndarray) -> np.ndarray:
        """Return the control u [2] for state [4]"""
        ...


def make_alpha(N: int = 256, seed: int = 0) -> MPPI:
    """Gaussian MPPI with the locked config, only N and seed changed"""
    return MPPI(MPPIConfig(N=N, seed=seed))


def make_expert(seed: int = 0) -> MPPI:
    """Expert MPPI (N = 2048, 3 iterations per step)"""
    return MPPI(replace(EXPERT_CONFIG, seed=seed))


@lru_cache(maxsize=None)
def _load_policy(path: Path) -> FlowPolicy | BCPolicy:
    kind = torch.load(path).get("kind", "flow")  # checkpoints without "kind" are flow checkpoints
    return load_bc_policy(path) if kind == "bc" else load_policy(path)


def get_policy(path: Path | str) -> FlowPolicy | BCPolicy:
    """FlowPolicy or BCPolicy chosen by the checkpoint's kind, loaded once per resolved path per process"""
    return _load_policy(Path(path).resolve())


class PolicyController:
    """Executes the first action of one policy chunk per step, replanning every step (T_a = 1)"""

    def __init__(self, policy: FlowPolicy | BCPolicy, seed: int = 0) -> None:
        self.policy = policy
        self.gen = torch.Generator().manual_seed(seed)  # sampling noise of this controller only
        self.scene: Scene | None = None
        self.debug: dict[str, torch.Tensor] = {}

    def reset(self, scene: Scene) -> None:
        self.scene = scene
        self.debug = {}

    def act(self, state: np.ndarray) -> np.ndarray:
        obs = encode_obs(np.asarray(state, dtype=np.float32), self.scene)
        chunk = self.policy.chunks(obs, 1, self.gen)[0]  # [H, 2], m/s^2
        self.debug = {"plan": chunk}
        return chunk[0].numpy()


def make_beta(seed: int = 0) -> PolicyController:
    """Flow-matching policy (checkpoints/flow.pt), one sampled chunk per step"""
    return PolicyController(get_policy(FLOW_CHECKPOINT), seed=seed)


def make_bc(seed: int = 0) -> PolicyController:
    """MSE behavior-cloning policy (checkpoints/bc_mse.pt); deterministic, so seed has no effect"""
    return PolicyController(get_policy(BC_CHECKPOINT), seed=seed)


CONTROLLERS: dict[str, Callable[..., Controller]] = {
    "alpha": make_alpha,
    "expert": make_expert,
    "beta": make_beta,
    "bc": make_bc,
}


def _summary(name: str, r: dict[str, Any]) -> str:
    outcome = "success" if r["success"] else "collision" if r["collision"] else "timeout"
    ess = "-" if r["mean_ess"] is None else f"{r['mean_ess']:.1f}"
    return f"{name:<9} {outcome:<9} steps {r['steps']:3d}  mean ESS {ess:>7}  {r['ms_per_step']:5.1f} ms/step"


def plot_modes() -> None:
    """Symmetric scene: flow chunks and BC's chunk from the start (open loop), beta and BC episodes (closed loop)"""
    import matplotlib.pyplot as plt

    from collect_data import passing_side  # imported here: collect_data imports this module

    scene = symmetric_scene()
    x0 = np.array([*scene.start, 0.0, 0.0], dtype=np.float32)  # at rest
    obs = encode_obs(x0, scene)
    flow, bc = get_policy(FLOW_CHECKPOINT), get_policy(BC_CHECKPOINT)
    y_mid = float(scene.start[1])  # mirror axis y = 5

    # (a) open loop
    X_flow = rollout(torch.as_tensor(x0), flow.chunks(obs, MODES_CHUNKS, torch.Generator().manual_seed(MODES_SEED)))
    above = X_flow[:, -1, 1] > y_mid
    n_above = int(above.sum())
    n_below = MODES_CHUNKS - n_above
    bc_chunk = bc.chunks(obs, 1)
    X_bc = rollout(torch.as_tensor(x0), bc_chunk)[0]
    print(f"(a) {MODES_CHUNKS} flow chunks from the start: final y above {y_mid:g}: {n_above}, below: {n_below}")
    print(f"    BC chunk: mean a_y {bc_chunk[0, :, 1].mean():+.3f} m/s^2, final y {X_bc[-1, 1]:.3f} m")

    # (b) closed loop
    runs = []
    for k in range(MODES_RUNS):
        r = run_episode(make_beta(seed=k), scene)
        side = passing_side(r["trajectory"], scene)
        runs.append((r, side))
        outcome = "success" if r["success"] else "collision" if r["collision"] else "timeout"
        print(f"(b) beta seed {k:2d}: {outcome:<9} steps {r['steps']:3d}  side {'left' if side > 0 else 'right'}")
    n_left = sum(side > 0 for _, side in runs)
    r_bc = run_episode(make_bc(), scene)
    outcome_bc = "success" if r_bc["success"] else "collision" if r_bc["collision"] else "timeout"
    print(f"    beta: left {n_left}, right {MODES_RUNS - n_left}, success {sum(r['success'] for r, _ in runs)} of {MODES_RUNS}")
    print(f"    BC: {outcome_bc} after {r_bc['steps']} steps")

    setup_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(2 * PANEL_SIZE + 0.4, PANEL_SIZE + 0.9), layout="constrained")
    left, right = PALETTE[0], PALETTE[2]
    for ax in (ax_a, ax_b):
        plot_scene(ax, scene)
        ax.set_xlabel(XLABEL)
    ax_a.set_ylabel(YLABEL)

    for k in range(MODES_CHUNKS):
        plot_trajectory(ax_a, X_flow[k], color=left if above[k] else right, linewidth=0.8, alpha=0.7)
    plot_trajectory(ax_a, X_bc, color=COLOR_REFERENCE, linewidth=2.4, zorder=5)
    ax_a.set_title(f"(a) open loop: {n_above} left, {n_below} right")

    for r, side in runs:
        plot_trajectory(ax_b, r["trajectory"], color=left if side > 0 else right, linewidth=1.0, alpha=0.8)
        if r["collision"]:
            mark_collision(ax_b, r["trajectory"][-1])
    plot_trajectory(ax_b, r_bc["trajectory"], color=COLOR_REFERENCE, linewidth=2.4, zorder=5)
    if r_bc["collision"]:
        mark_collision(ax_b, r_bc["trajectory"][-1])
    ax_b.set_title(f"(b) closed loop: {n_left} left, {MODES_RUNS - n_left} right")

    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], color=left, linewidth=1.2, label="flow, left of the blocker"),
        Line2D([], [], color=right, linewidth=1.2, label="flow, right of the blocker"),
        Line2D([], [], color=COLOR_REFERENCE, linewidth=2.4, label="BC"),
    ]
    found = dict(zip(*reversed(ax_b.get_legend_handles_labels())))
    handles += [found[name] for name in ("start", "goal", "collision") if name in found]
    fig.legend(handles=handles, loc="outside lower center", ncols=3)
    save_figure(fig, "modes_symmetric", (".png", ".pdf"))


def run_checks() -> None:
    """Determinism and one episode of every controller on scene 0"""
    scene = make_scene(FIGURE_SEEDS[0])

    runs = [run_episode(CONTROLLERS["alpha"](N=256, seed=0), scene) for _ in range(2)]
    for i, r in enumerate(runs):
        print(_summary(f"alpha #{i + 1}", r))
    same = np.array_equal(runs[0]["trajectory"], runs[1]["trajectory"])
    print(f"identical trajectories: {same}")

    print(_summary("expert", run_episode(CONTROLLERS["expert"](seed=0), scene)))

    runs = [run_episode(CONTROLLERS["beta"](seed=0), scene) for _ in range(2)]
    for i, r in enumerate(runs):
        print(_summary(f"beta #{i + 1}", r))
    same = np.array_equal(runs[0]["trajectory"], runs[1]["trajectory"])
    print(f"identical trajectories: {same}")
    print(_summary("beta s1", run_episode(CONTROLLERS["beta"](seed=1), scene)))

    print(_summary("bc", run_episode(CONTROLLERS["bc"](seed=0), scene)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Controller checks")
    parser.add_argument("--modes", action="store_true", help="flow chunks against BC on the symmetric scene, results/modes_symmetric.png")
    args = parser.parse_args()
    if args.modes:
        plot_modes()
    else:
        run_checks()
