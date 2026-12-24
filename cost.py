"""Step cost shared by all controllers: goal distance, control effort and collision penalty"""

import time
from typing import Callable

import torch

from env import (
    DT,
    H,
    PANEL_SIZE,
    RESULTS_DIR,
    U_MAX,
    XLABEL,
    YLABEL,
    in_collision,
    make_scene,
    plot_scene,
    plot_trajectory,
    rollout,
    scene_to_torch,
    setup_style,
)

W_G = 1.0  # 1/m^2, goal distance weight
W_U = 0.1  # s^4/m^2, control effort weight
COLLISION_PENALTY = 1000.0  # per colliding step
SAFETY_MARGIN = 0.15  # m, obstacle inflation used only inside the cost


Dist = Callable[[torch.Tensor], torch.Tensor]  # positions [..., 2] -> distance to the goal [...], m


def step_cost(
    p: torch.Tensor, u: torch.Tensor, goal: torch.Tensor, obstacles: torch.Tensor, dist: Dist | None = None
) -> torch.Tensor:
    """Cost of [..., 2] positions and [..., 2] controls, returned as [...]; dist replaces the straight-line distance to goal"""
    goal_term = W_G * (((p - goal) ** 2).sum(dim=-1) if dist is None else dist(p) ** 2)
    effort_term = W_U * (u**2).sum(dim=-1)
    hit = in_collision(p, obstacles, margin=SAFETY_MARGIN).to(p.dtype)
    return goal_term + effort_term + COLLISION_PENALTY * hit


def trajectory_cost(
    X: torch.Tensor, U: torch.Tensor, goal: torch.Tensor, obstacles: torch.Tensor, dist: Dist | None = None
) -> torch.Tensor:
    """Total cost [N] of states [N, H+1, 4] and controls [N, H, 2], pairing u_t with x_{t+1}"""
    return step_cost(X[:, 1:, :2], U, goal, obstacles, dist).sum(dim=1)


def benchmark(seed: int = 0, n_warmup: int = 5, n_runs: int = 50) -> None:
    """Time rollout + trajectory_cost on random inputs and plot 50 rollouts colored by cost"""
    scene = make_scene(0)
    st = scene_to_torch(scene)
    gen = torch.Generator().manual_seed(seed)

    def sample_u(n: int) -> torch.Tensor:
        return (2.0 * torch.rand(n, H, 2, generator=gen) - 1.0) * U_MAX  # Uniform(-U_MAX, U_MAX)

    def evaluate(U: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        X = rollout(st.x0, U)
        return X, trajectory_cost(X, U, st.goal, st.obstacles)

    print(f"\nbenchmark: rollout + trajectory_cost, H = {H}, {torch.get_num_threads()} CPU threads")
    timings = {}
    for n in (256, 1000, 2048):
        U = sample_u(n)
        for _ in range(n_warmup):
            evaluate(U)
        ms = torch.empty(n_runs, dtype=torch.float64)
        for k in range(n_runs):
            t0 = time.perf_counter()
            evaluate(U)
            ms[k] = 1e3 * (time.perf_counter() - t0)
        timings[n] = ms.mean().item()
        print(f"N = {n:5d}: {ms.mean().item():6.3f} +- {ms.std().item():.3f} ms")
    expert_ms = 3 * timings[2048]
    print(f"expert (2048 samples x 3 iterations): ~{expert_ms:.2f} ms per control step, budget {1e3 * DT:.0f} ms")

    # 50 of 1000 random rollouts, colored by cost
    U = sample_u(1000)
    X, S = evaluate(U)
    setup_style()
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    idx = torch.argsort(S[:50], descending=True)  # draw expensive first so cheap ones end on top
    norm = Normalize(vmin=S[:50].min().item(), vmax=S[:50].max().item())
    cmap = plt.get_cmap("viridis")  # dark = low cost
    fig, ax = plt.subplots(figsize=(PANEL_SIZE + 0.8, PANEL_SIZE), layout="constrained")
    plot_scene(ax, scene)
    for i in idx.tolist():
        plot_trajectory(ax, X[i], color=cmap(norm(S[i].item())), linewidth=0.8, alpha=0.9)
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, label="trajectory cost")
    ax.set_title(f"50 random rollouts, H = {H}")
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(YLABEL)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "random_rollouts.png"
    fig.savefig(out, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    st = scene_to_torch(make_scene(0))
    direction = (st.goal - st.start) / torch.linalg.norm(st.goal - st.start)
    controls = {
        "(a) zero input": torch.zeros(2),
        "(b) 2 m/s^2 towards goal": 2.0 * direction,
        "(c) 2 m/s^2 in -x (left wall)": torch.tensor([-2.0, 0.0]),
    }
    U = torch.stack([u.expand(H, 2) for u in controls.values()])  # [3, H, 2]
    X = rollout(st.x0, U)  # [3, H+1, 4]
    S = trajectory_cost(X, U, st.goal, st.obstacles)  # [3]
    hits_cost = in_collision(X[:, 1:, :2], st.obstacles, margin=SAFETY_MARGIN).sum(dim=1)
    hits_real = in_collision(X[:, 1:, :2], st.obstacles).sum(dim=1)

    print(f"scene 0: start {st.start.tolist()}, goal {st.goal.tolist()}, H = {H}")
    for k, name in enumerate(controls):
        print(
            f"{name:32s} cost {S[k].item():9.2f}   colliding steps: {hits_cost[k].item():2d} with margin, "
            f"{hits_real[k].item():2d} real   final p = {[round(v, 2) for v in X[k, -1, :2].tolist()]}"
        )

    benchmark()
