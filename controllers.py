"""Controllers sharing the reset(scene) and act(state) -> u interface"""

import argparse
import math
import time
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
from cost import trajectory_cost
from flow_policy import EULER_STEPS, FLOW_CHECKPOINT, FlowPolicy, load_policy
from mppi import EXPERT_CONFIG, MPPI, MPPIConfig
from obs import encode_obs

POLICY_FRACTION = 0.5  # gamma: share of the N rollouts sampled from the flow policy
N_ANNEAL = 2  # delta, epsilon: annealing iterations per control step
BETA1 = 2.0  # decay of the noise over the iterations, math.inf = none
BETA2 = 2.0  # decay of the noise towards the first action of the horizon, math.inf = none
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


def make_alpha(N: int = 256, seed: int = 0, lam: float = 1.0) -> MPPI:
    """Gaussian MPPI with the locked config, only N, seed and (for E3) the temperature lam changed"""
    return MPPI(MPPIConfig(N=N, seed=seed, lam=lam))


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

    def __init__(self, policy: FlowPolicy | BCPolicy, seed: int = 0, n_euler: int = EULER_STEPS) -> None:
        self.policy = policy
        self.n_euler = n_euler  # used only by a FlowPolicy
        self.gen = torch.Generator().manual_seed(seed)  # sampling noise of this controller only
        self.scene: Scene | None = None
        self.debug: dict[str, torch.Tensor] = {}
        self.profile = False  # as in MPPI
        self.phase_s = {"policy": 0.0, "rollout": 0.0}

    def reset(self, scene: Scene) -> None:
        self.scene = scene
        self.debug = {}
        self.phase_s = {"policy": 0.0, "rollout": 0.0}

    def act(self, state: np.ndarray) -> np.ndarray:
        kwargs = {"n_steps": self.n_euler} if isinstance(self.policy, FlowPolicy) else {}
        t0 = time.perf_counter()
        obs = encode_obs(np.asarray(state, dtype=np.float32), self.scene)
        chunk = self.policy.chunks(obs, 1, self.gen, **kwargs)[0]  # [H, 2], m/s^2
        if self.profile:
            self.phase_s["policy"] += time.perf_counter() - t0
        self.debug = {"plan": chunk}
        return chunk[0].numpy()


def make_beta(seed: int = 0, n_euler: int = EULER_STEPS, ckpt: Path = FLOW_CHECKPOINT) -> PolicyController:
    """Flow-matching policy of checkpoint ckpt, one chunk per step sampled with n_euler Euler steps"""
    return PolicyController(get_policy(ckpt), seed=seed, n_euler=n_euler)


def make_bc(seed: int = 0) -> PolicyController:
    """MSE behavior-cloning policy (checkpoints/bc_mse.pt); deterministic, so seed has no effect"""
    return PolicyController(get_policy(BC_CHECKPOINT), seed=seed)


class GuidedMPPI(MPPI):
    """MPPI whose first n_policy samples are flow-policy chunks and the other N - n_policy Gaussian perturbations"""

    def __init__(
        self,
        cfg: MPPIConfig,
        policy: FlowPolicy,
        n_policy: int,
        device: torch.device | str = "cpu",
        n_euler: int = EULER_STEPS,
    ) -> None:
        if not 0 <= n_policy <= cfg.N:
            raise ValueError(f"n_policy must be in [0, {cfg.N}], got {n_policy}")
        super().__init__(cfg, device)
        self.policy = policy
        self.n_policy = n_policy
        self.n_euler = n_euler
        self.raw_scene: Scene | None = None
        self._reset_sums()

    def _reset_sums(self) -> None:
        self._n_updates = 0
        self._sum_w_policy = 0.0
        self._sum_best_policy = 0.0

    def reset(self, scene: Scene) -> None:
        super().reset(scene)
        self.raw_scene = scene  # encode_obs needs the Scene, MPPI keeps only tensors
        self._reset_sums()

    @property
    def mean_w_policy(self) -> float | None:
        """Mean total weight of the policy samples over this episode's updates"""
        return self._sum_w_policy / self._n_updates if self._n_updates else None

    @property
    def mean_best_policy(self) -> float | None:
        """Share of this episode's updates whose cheapest sample came from the policy"""
        return self._sum_best_policy / self._n_updates if self._n_updates else None

    def _sample(
        self, x: torch.Tensor, n: int | None = None, n_policy: int | None = None, sigma: float | torch.Tensor | None = None
    ) -> torch.Tensor:
        """n control sequences [n, H, 2]: n_policy policy chunks from state x, then Gaussian perturbations of U

        Defaults: cfg.N, self.n_policy and cfg.sigma; sigma may also be a tensor [1, H, 1]
        """
        cfg = self.cfg
        K = self.n_policy if n_policy is None else n_policy
        G = (cfg.N if n is None else n) - K
        sigma = cfg.sigma if sigma is None else sigma
        parts = []
        if K > 0:
            t0 = time.perf_counter()
            obs = encode_obs(x.cpu().numpy(), self.raw_scene)
            parts.append(self.policy.chunks(obs, K, self.gen, n_steps=self.n_euler).to(self.device))  # [K, H, 2], already within the input limits
            if self.profile:
                self.phase_s["policy"] += time.perf_counter() - t0
        eps = sigma * torch.randn(G, cfg.H, 2, generator=self.gen, device=self.device)
        parts.append((self.U + eps).clamp(-self.u_max, self.u_max))
        return torch.cat(parts) if len(parts) > 1 else parts[0]  # policy samples first

    def _improve(self, x: torch.Tensor) -> None:
        V = self._sample(x)
        # From here on identical to MPPI._improve
        eps = V - self.U
        S, w = self._score(x, V)
        self.debug.update(self._policy_stats(S, w))
        self.U = self.U +(w[:, None, None] * eps).sum(dim=0)  # equals sum_k w_k V_k since sum_k w_k = 1

    def _score(self, x: torch.Tensor, V: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Costs S [N] and weights w [N] of the samples V from state x; fills debug"""
        cfg, st = self.cfg, self.scene
        t0 = time.perf_counter()
        X = rollout(x, V, self.robot.step)
        S = trajectory_cost(X, V, st.goal, st.obstacles, st.dist)
        if self.profile:
            self.phase_s["rollout"] += time.perf_counter() - t0
        # Plain exp(-S / lambda) weights: the base distribution is the sampling distribution itself
        # (alpha = 1 in Williams et al. 2018, Sec. III-D2, extended to the policy-Gaussian mixture)
        w = torch.softmax(-(S - S.min()) / cfg.lam, dim=0)
        self.debug = {"X": X, "S": S, "w": w, "ess": 1.0 / (w**2).sum()}
        return S, w

    def _policy_stats(self, S: torch.Tensor, w: torch.Tensor) -> dict[str, torch.Tensor]:
        """Debug entries of an update whose first n_policy samples are policy chunks; adds them to the running sums"""
        K = self.n_policy
        w_policy = w[:K].sum()
        best_policy = torch.tensor(float(int(torch.argmin(S)) < K))
        self._n_updates += 1
        self._sum_w_policy += float(w_policy)
        self._sum_best_policy += float(best_policy)
        return {"n_policy": torch.tensor(K), "w_policy": w_policy, "best_policy": best_policy}


class RefinedGuidedMPPI(GuidedMPPI):
    """Guided MPPI that keeps only its cheapest sample and refines it with n_refine Gaussian MPPI iterations"""

    def __init__(
        self, cfg: MPPIConfig, policy: FlowPolicy, n_policy: int, n_refine: int, device: torch.device | str = "cpu"
    ) -> None:
        if n_refine < 0:
            raise ValueError(f"n_refine must be >= 0, got {n_refine}")
        super().__init__(cfg, policy, n_policy, device)
        self.n_refine = n_refine

    def _improve(self, x: torch.Tensor) -> None:
        cfg, st = self.cfg, self.scene
        V = self._sample(x)
        S, w = self._score(x, V)
        self.debug.update(self._policy_stats(S, w))  # as in GuidedMPPI
        # Coarse proposal from the mixture, then local refinement (Xue et al. 2024, Sec. III-B)
        U = V[int(torch.argmin(S))]
        for _ in range(self.n_refine):
            # Williams et al. 2018, Algorithms 1 and 2, around the picked sequence
            eps = cfg.sigma * torch.randn(cfg.N, cfg.H, 2, generator=self.gen, device=self.device)
            V2 = (U + eps).clamp(-self.u_max, self.u_max)
            S2 = trajectory_cost(rollout(x, V2, self.robot.step), V2, st.goal, st.obstacles, st.dist)
            w2 = torch.softmax(-(S2 - S2.min()) / cfg.lam, dim=0)
            U = U + (w2[:, None, None] * (V2 - U)).sum(dim=0)
        self.U = U


def annealed_sigma(cfg: MPPIConfig, n_anneal: int, beta1: float, beta2: float) -> list[torch.Tensor]:
    """Noise standard deviation per horizon step [1, H, 1] of every iteration, first iteration (i = n_anneal) first"""
    # Xue et al. 2024, eq. 7
    h = torch.arange(1, cfg.H + 1, dtype=torch.float32)
    sigmas = []
    for i in range(n_anneal, 0, -1):
        log_var = -(n_anneal - i) / (beta1 * n_anneal) - (cfg.H - h) / (beta2 * cfg.H)
        sigmas.append((cfg.sigma * torch.exp(0.5 * log_var)).view(1, cfg.H, 1))
    return sigmas


class AnnealedMPPI(GuidedMPPI):
    """MPPI that splits its cfg.N rollouts over n_anneal updates with decreasing noise; policy chunks only in the first"""

    def __init__(
        self,
        cfg: MPPIConfig,
        n_anneal: int,
        beta1: float,
        beta2: float,
        policy: FlowPolicy | None = None,
        n_policy: int = 0,
        device: torch.device | str = "cpu",
        n_euler: int = EULER_STEPS,
    ) -> None:
        if not 1 <= n_anneal <= cfg.N:
            raise ValueError(f"n_anneal must be in [1, {cfg.N}], got {n_anneal}")
        if cfg.n_iters != 1:
            raise ValueError("n_iters must be 1: cfg.N is the total over the annealing iterations")
        if policy is None and n_policy > 0:
            raise ValueError("n_policy > 0 needs a policy")
        super().__init__(cfg, policy, n_policy, device, n_euler)
        self.sigmas = [s.to(self.device) for s in annealed_sigma(cfg, n_anneal, beta1, beta2)]
        base, extra = divmod(cfg.N, n_anneal)
        self.n_samples = [base + (j < extra) for j in range(n_anneal)]  # sums to cfg.N
        if n_policy > self.n_samples[0]:
            raise ValueError(f"n_policy must be at most {self.n_samples[0]}, the samples of the first iteration, got {n_policy}")

    def _improve(self, x: torch.Tensor) -> None:
        policy_stats = {}
        for j, (n, sigma) in enumerate(zip(self.n_samples, self.sigmas)):
            V = self._sample(x, n, self.n_policy if j == 0 else 0, sigma)
            eps = V - self.U  # noise actually applied
            S, w = self._score(x, V)
            if j == 0 and self.policy is not None:
                policy_stats = self._policy_stats(S, w)
            self.U = self.U + (w[:, None, None] * eps).sum(dim=0)
        # X, S, w and ess of the last iteration, the policy entries of the first
        self.debug.update(policy_stats, n_anneal=torch.tensor(len(self.sigmas)))


def make_gamma(
    N: int = 256,
    seed: int = 0,
    frac: float = POLICY_FRACTION,
    lam: float = 1.0,
    n_euler: int = EULER_STEPS,
    ckpt: Path = FLOW_CHECKPOINT,
) -> GuidedMPPI:
    """MPPI with round(frac * N) of its N rollouts from the flow policy of checkpoint ckpt, the rest Gaussian"""
    cfg = MPPIConfig(N=N, seed=seed, lam=lam)
    return GuidedMPPI(cfg, get_policy(ckpt), round(frac * N), n_euler=n_euler)


def make_gamma_refine(
    N: int = 256, seed: int = 0, n_refine: int = 2, lam: float = 1.0, frac: float = POLICY_FRACTION
) -> RefinedGuidedMPPI:
    """Gamma's sampling, then the cheapest sample refined by n_refine Gaussian MPPI iterations of N samples each"""
    cfg = MPPIConfig(N=N, seed=seed, lam=lam)
    return RefinedGuidedMPPI(cfg, get_policy(FLOW_CHECKPOINT), round(frac * N), n_refine)


def make_dial(
    N: int = 256, seed: int = 0, n_anneal: int = N_ANNEAL, beta1: float = BETA1, beta2: float = BETA2
) -> AnnealedMPPI:
    """Delta: annealed Gaussian MPPI, N rollouts in total over n_anneal iterations"""
    return AnnealedMPPI(MPPIConfig(N=N, seed=seed), n_anneal, beta1, beta2)


def make_dial_gamma(
    N: int = 256,
    seed: int = 0,
    n_anneal: int = N_ANNEAL,
    beta1: float = BETA1,
    beta2: float = BETA2,
    frac: float = POLICY_FRACTION,
    ckpt: Path = FLOW_CHECKPOINT,
) -> AnnealedMPPI:
    """Epsilon: delta with the share frac of the first iteration's rollouts from the flow policy of checkpoint ckpt"""
    cfg = MPPIConfig(N=N, seed=seed)
    return AnnealedMPPI(cfg, n_anneal, beta1, beta2, get_policy(ckpt), round(frac * N / n_anneal))


CONTROLLERS: dict[str, Callable[..., Controller]] = {
    "alpha": make_alpha,
    "expert": make_expert,
    "beta": make_beta,
    "bc": make_bc,
    "gamma": make_gamma,
    "dial": make_dial,
    "dial_gamma": make_dial_gamma,
}


def _summary(name: str, r: dict[str, Any]) -> str:
    outcome = "success" if r["success"] else "collision" if r["collision"] else "timeout"
    ess = "-" if r["mean_ess"] is None else f"{r['mean_ess']:.1f}"
    return f"{name:<9} {outcome:<9} steps {r['steps']:3d}  mean ESS {ess:>7}  {r['ms_per_step']:5.1f} ms/step"


def _guided_summary(name: str, c: GuidedMPPI, r: dict[str, Any]) -> str:
    """_summary plus the episode means of the policy samples' total weight and of best-sample-from-policy"""
    return f"{_summary(name, r)}  w_policy {c.mean_w_policy:.3f}  best_policy {c.mean_best_policy:.3f}"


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

    runs = []
    for i in range(2):
        c = CONTROLLERS["gamma"](N=256, seed=0)
        runs.append(run_episode(c, scene))
        print(_guided_summary(f"gamma #{i + 1}", c, runs[-1]))
    same = np.array_equal(runs[0]["trajectory"], runs[1]["trajectory"])
    print(f"identical trajectories: {same}")
    c = CONTROLLERS["gamma"](N=256, seed=1)
    print(_guided_summary("gamma s1", c, run_episode(c, scene)))

    c = GuidedMPPI(MPPIConfig(N=256, seed=0), get_policy(FLOW_CHECKPOINT), n_policy=0)
    r_k0 = run_episode(c, scene)
    r_alpha = run_episode(CONTROLLERS["alpha"](N=256, seed=0), scene)
    print(_guided_summary("gamma K=0", c, r_k0))
    print(_summary("alpha", r_alpha))
    same = np.array_equal(r_k0["trajectory"], r_alpha["trajectory"])
    print(f"n_policy = 0 identical to alpha: {same}")

    # One iteration without decay is the plain update
    cfg = MPPIConfig(N=256, seed=0)
    r = run_episode(AnnealedMPPI(cfg, 1, math.inf, math.inf), scene)
    same = np.array_equal(r["trajectory"], r_alpha["trajectory"])
    print(f"annealed, n_anneal = 1, no decay, identical to alpha: {same}")
    r = run_episode(AnnealedMPPI(cfg, 1, math.inf, math.inf, get_policy(FLOW_CHECKPOINT), 128), scene)
    same = np.array_equal(r["trajectory"], runs[0]["trajectory"])
    print(f"annealed, n_anneal = 1, no decay, n_policy = 128, identical to gamma: {same}")

    print(_summary("dial", run_episode(CONTROLLERS["dial"](N=256, seed=0, n_anneal=2), scene)))
    c = CONTROLLERS["dial_gamma"](N=256, seed=0, n_anneal=2)
    print(_guided_summary("dial_gamma", c, run_episode(c, scene)))

    for n_anneal in (2, 4):
        print(f"sigma for I = {n_anneal}, beta1 = {BETA1:g}, beta2 = {BETA2:g}: first and last action")
        for j, s in enumerate(annealed_sigma(cfg, n_anneal, BETA1, BETA2)):
            print(f"  iteration {j + 1} (i = {n_anneal - j}): {s[0, 0, 0]:.4f} {s[0, -1, 0]:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Controller checks")
    parser.add_argument("--modes", action="store_true", help="flow chunks against BC on the symmetric scene, results/modes_symmetric.png")
    args = parser.parse_args()
    if args.modes:
        plot_modes()
    else:
        run_checks()
