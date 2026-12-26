"""Model Predictive Path Integral (MPPI) controller with warm start"""

import argparse
import csv
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.patches import Polygon

from cost import step_cost, trajectory_cost
from env import (
    COLOR_TRAJ,
    DT,
    H,
    LEVEL_ALPHA,
    PALETTE,
    PANEL_SIZE,
    RESULTS_DIR,
    ROBOT_LENGTH,
    ROBOT_WIDTH,
    TUNE_SEEDS,
    WORLD,
    XLABEL,
    YLABEL,
    Robot,
    Scene,
    add_legend,
    make_scene,
    mark_collision,
    plot_scene,
    plot_trajectory,
    rollout,
    run_episode,
    save_figure,
    scene_figure,
    scene_to_torch,
    setup_style,
)
from env_unicycle import UNICYCLE, plot_levels


@dataclass
class MPPIConfig:
    N: int = 256  # samples per iteration
    H: int = H  # horizon, steps
    lam: float = 1.0  # temperature
    sigma: float = 1.0  # m/s^2, noise std per axis
    n_iters: int = 1  # updates per control step
    seed: int = 0


EXPERT_CONFIG = MPPIConfig(N=2048, n_iters=3)


class MPPI:
    """Gaussian MPPI over a plan of H controls"""

    def __init__(self, cfg: MPPIConfig, device: torch.device | str = "cpu") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.gen = torch.Generator(device=self.device).manual_seed(cfg.seed)
        self.scene = None
        self.robot: Robot | None = None
        self.u_max: torch.Tensor | None = None  # [2] input limits of the scene's robot
        self.U = torch.zeros(cfg.H, 2, device=self.device)
        self.debug: dict[str, torch.Tensor] = {}
        self.profile = False  # True: add the seconds of each phase to phase_s
        self.phase_s = {"policy": 0.0, "rollout": 0.0}  # sums since reset

    def reset(self, scene: Scene) -> None:
        self.scene = scene_to_torch(scene, self.device)
        self.robot = scene.robot
        self.u_max = torch.tensor(scene.robot.u_max, device=self.device)
        self.U = torch.zeros(self.cfg.H, 2, device=self.device)
        self.debug = {}
        self.phase_s = {"policy": 0.0, "rollout": 0.0}

    def _improve(self, x: torch.Tensor) -> None:
        cfg, st = self.cfg, self.scene
        # Williams et al. 2018, Algorithms 1 and 2
        eps = cfg.sigma * torch.randn(cfg.N, cfg.H, 2, generator=self.gen, device=self.device)
        V = (self.U + eps).clamp(-self.u_max, self.u_max)
        eps = V - self.U  # noise actually applied
        t0 = time.perf_counter()
        X = rollout(x, V, self.robot.step)
        S = trajectory_cost(X, V, st.goal, st.obstacles, st.dist)
        if self.profile:
            self.phase_s["rollout"] += time.perf_counter() - t0
        w = torch.softmax(-(S - S.min()) / cfg.lam, dim=0)
        self.U = self.U + (w[:, None, None] * eps).sum(dim=0)
        ess = 1.0 / (w**2).sum()
        self.debug = {"X": X, "S": S, "w": w, "ess": ess}

    def plan(self, x: torch.Tensor) -> torch.Tensor:
        """Run n_iters updates from state x and return the plan [H, 2]"""
        for _ in range(self.cfg.n_iters):
            self._improve(x)
        return self.U.clone()

    def act(self, state: np.ndarray | torch.Tensor) -> np.ndarray:
        """Plan from state [4], return u0 [2] and shift the plan for the next call"""
        x = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        U = self.plan(x)
        self.debug["plan"] = U
        # Warm start: shift left, new last control (0, 0) as in Williams et al. 2018, Table II
        self.U = torch.cat([U[1:], torch.zeros(1, 2, device=self.device)])
        return U[0].cpu().numpy()


W_FLOOR = 1e-30  # lowest w / max(w) on the log color scale (cost gap ~69 at lam = 1); smaller weights share the lightest color


def plot_weighted_samples(ax, X: torch.Tensor, w: torch.Tensor, linewidth: float = 0.6):
    """Draw [N, H+1, 4] samples colored by w / max(w) on a log scale, heaviest on top; returns a mappable for a colorbar"""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    rel = (w / w.max()).clamp(min=W_FLOOR)
    cmap = LinearSegmentedColormap.from_list("weight", ["#dde6ef", COLOR_TRAJ, "#0b2545"])
    norm = LogNorm(vmin=W_FLOOR, vmax=1.0)
    for k in torch.argsort(rel).tolist():
        plot_trajectory(ax, X[k], color=cmap(norm(rel[k].item())), linewidth=linewidth)
    return ScalarMappable(norm=norm, cmap=cmap)


def plot_one_step() -> None:
    """One planning update from the start of scene 0, samples colored by weight"""
    import matplotlib.pyplot as plt

    scene = make_scene(0)
    mppi = MPPI(MPPIConfig())
    mppi.reset(scene)
    U = mppi.plan(mppi.scene.x0)
    X_plan = rollout(mppi.scene.x0, U[None])[0]  # [H+1, 4]

    d = mppi.debug
    S, w = d["S"], d["w"]
    print(f"one step: S min {S.min().item():.2f}, mean {S.mean().item():.2f}, max {S.max().item():.2f}")
    print(f"one step: ESS {d['ess'].item():.2f} of N = {mppi.cfg.N}, max weight {w.max().item():.3f}")
    rel = torch.sort(w / w.max(), descending=True).values
    print(f"one step: w/max(w) of the top 4: {[f'{v:.1e}' for v in rel[:4].tolist()]}, "
          f"above {W_FLOOR:.0e}: {(rel > W_FLOOR).sum().item()} samples")

    fig, ax = plt.subplots(figsize=(PANEL_SIZE + 0.8, PANEL_SIZE), layout="constrained")
    plot_scene(ax, scene)
    mappable = plot_weighted_samples(ax, d["X"], w)
    plot_trajectory(ax, X_plan, color=PALETTE[2], linewidth=2.0, linestyle="--", zorder=5, label="new plan")
    fig.colorbar(mappable, ax=ax, label=r"$w_k / w_{\max}$")
    ax.legend(loc="upper left")
    ax.set_title(f"MPPI, one update ($N$ = {mppi.cfg.N})")
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(YLABEL)
    save_figure(fig, "mppi_one_step")


def run_five_scenes() -> None:
    """Closed-loop MPPI on scenes 0-4, a fresh controller with the same seed per scene"""
    seeds = range(5)
    scenes = [make_scene(s) for s in seeds]
    results = []
    for seed, scene in zip(seeds, scenes):
        r = run_episode(MPPI(MPPIConfig()), scene)
        outcome = "success" if r["success"] else "collision" if r["collision"] else "timeout"
        results.append((r, outcome))
        print(
            f"seed {seed}: {outcome:9s} steps {r['steps']:3d}   mean ESS {r['mean_ess']:.2f}   "
            f"{r['ms_per_step']:.2f} ms/step"
        )

    fig, axes = scene_figure(scenes, [f"seed {s}, {o} ({r['steps']})" for s, (r, o) in zip(seeds, results)])
    for ax, (r, outcome) in zip(axes, results):
        plot_trajectory(ax, r["trajectory"], label="MPPI trajectory")
        if outcome == "collision":
            mark_collision(ax, r["trajectory"][-1])
    add_legend(axes, ["start", "goal", "MPPI trajectory", "collision"])
    save_figure(fig, "mppi_5_scenes")


GIF_SAMPLES = 64  # faint sampled trajectories per frame
GIF_TOP = 5  # highest-weight samples drawn darker
GIF_CHUNK_ALPHA = 0.5  # extra policy chunks, unweighted
GIF_SIZE = 4.2  # in
GIF_DPI = 100
WORLD_HALF = WORLD / 2


def _plot_robot(ax: Axes, scene: Scene, x: torch.Tensor) -> None:
    """The robot at state x [4]: a triangle along theta for the unicycle, otherwise a disc"""
    style = {"facecolor": PALETTE[2], "edgecolor": "black", "linewidth": 0.8, "zorder": 6}
    if scene.robot.name == UNICYCLE.name:  # by name, as in encode_obs
        px, py, theta = x[:3].tolist()
        forward = np.array([math.cos(theta), math.sin(theta)])
        side = np.array([-forward[1], forward[0]])
        tail = np.array([px, py]) - ROBOT_LENGTH / 3 * forward  # the position is the centroid
        corners = [tail + ROBOT_LENGTH * forward, tail + ROBOT_WIDTH / 2 * side, tail - ROBOT_WIDTH / 2 * side]
        ax.add_patch(Polygon(corners, **style))
    else:
        ax.plot(
            *x[:2].tolist(), "o", markersize=7, markerfacecolor=style["facecolor"],
            markeredgecolor=style["edgecolor"], markeredgewidth=style["linewidth"], zorder=style["zorder"],
        )


def _render_frame(
    scene: Scene,
    path_xy: torch.Tensor,
    text: str,
    X: torch.Tensor | None = None,
    w: torch.Tensor | None = None,
    X_plan: torch.Tensor | None = None,
    collision: bool = False,
    n_policy: int | None = None,
) -> np.ndarray:
    """Draw one GIF frame and return it as an [height, width, 3] uint8 array

    With n_policy (guided MPPI) the first n_policy samples are policy samples, drawn in PALETTE[1], the rest Gaussian;
    a scene with a distance map gets its level sets in the background
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(GIF_SIZE, GIF_SIZE), dpi=GIF_DPI, layout="constrained")
    plot_scene(ax, scene)
    if scene.dist is not None:
        plot_levels(ax, scene, float(scene.dist.values.max()), LEVEL_ALPHA)
    if n_policy is not None:
        for lo, hi, color in ((0, n_policy, PALETTE[1]), (n_policy, len(X), COLOR_TRAJ)):
            if hi == lo:
                continue
            for k in range(lo, min(lo + GIF_SAMPLES, hi)):
                plot_trajectory(ax, X[k], color=color, linewidth=0.6, alpha=0.15, zorder=3)
            for k in torch.topk(w[lo:hi], min(GIF_TOP, hi - lo)).indices.tolist():  # heaviest of this group
                plot_trajectory(ax, X[lo + k], color=color, linewidth=0.9, alpha=0.6, zorder=3.5)
    else:
        if X is not None:
            for k in range(min(GIF_SAMPLES, len(X))):
                plot_trajectory(ax, X[k], linewidth=0.6, alpha=0.15 if w is not None else GIF_CHUNK_ALPHA, zorder=3)
        if w is not None:
            for k in torch.topk(w, GIF_TOP).indices.tolist():
                plot_trajectory(ax, X[k], linewidth=0.9, alpha=0.6, zorder=3.5)
    if X_plan is not None:
        plot_trajectory(ax, X_plan, color=PALETTE[2], linewidth=2.2, zorder=5)
    plot_trajectory(ax, path_xy, color="black", linewidth=1.4, zorder=4.5)
    _plot_robot(ax, scene, path_xy[-1])
    if collision:
        mark_collision(ax, path_xy[-1])
    top = scene.goal[1] < WORLD_HALF  # text box in the right corner away from the goal
    ax.text(
        0.97, 0.97 if top else 0.03, text, transform=ax.transAxes, ha="right", va="top" if top else "bottom",
        fontsize=9, zorder=7,
        bbox={"boxstyle": "square,pad=0.3", "facecolor": "white", "edgecolor": "black", "linewidth": 0.6},
    )
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(YLABEL)
    fig.canvas.draw()
    frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return frame


def save_episode_gif(scene: Scene, r: dict, path: Path, extra: list[torch.Tensor] | None = None) -> list[np.ndarray]:
    """Save a recorded episode as a real-time GIF, one frame per control step; returns the step frames and the outcome frame

    MPPI frames show the weighted samples (guided MPPI: policy and Gaussian samples in two colors, plus the policy
    weight share); policy frames (no "ess" in the debug) show the executed chunk and, if given, extra[t] [K, H, 2]
    further chunks from the same observation
    """
    import imageio.v3 as iio

    traj = torch.as_tensor(r["trajectory"])
    frames = []
    for t, dbg in enumerate(r["debug"]):
        X_plan = rollout(traj[t], dbg["plan"][None], scene.robot.step)[0]  # plan executed from x_t
        n_policy = int(dbg["n_policy"]) if "n_policy" in dbg else None
        if "ess" in dbg:
            text = f"step {t}\nESS {float(dbg['ess']):.1f}\nbest cost {dbg['S'].min().item():.1f}"
            if n_policy is not None:
                text += f"\npolicy weight {float(dbg['w_policy']):.2f}"
            X, w = dbg["X"], dbg["w"]
        else:
            u0 = dbg["plan"][0]
            text = f"step {t}\n$u_0$ = ({u0[0]:+.2f}, {u0[1]:+.2f}) m/s$^2$"
            X, w = (rollout(traj[t], extra[t], scene.robot.step) if extra is not None else None), None
        if int(dbg.get("n_anneal", 1)) > 1:
            n_policy = None  # annealed MPPI: X is the last iteration, all Gaussian
        frames.append(_render_frame(scene, traj[: t + 1], text, X, w, X_plan, n_policy=n_policy))

    outcome = "success" if r["success"] else "collision" if r["collision"] else "timeout"
    final = _render_frame(scene, traj, f"{outcome}\nafter {r['steps']} steps", collision=r["collision"])
    hold = [final] * round(1.0 / DT)  # hold the outcome for 1 s

    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, np.stack(frames + hold), duration=1e3 * DT, loop=0)  # ms per frame, 1/DT fps = real time
    print(f"saved {path} ({len(frames) + len(hold)} frames, {outcome} after {r['steps']} steps)")
    return frames + [final]


def make_gif(scene_seed: int, path: Path = RESULTS_DIR / "mppi_episode.gif") -> dict:
    """Run one recorded MPPI episode and save it as a GIF"""
    scene = make_scene(scene_seed)
    r = run_episode(MPPI(MPPIConfig()), scene, record=True)
    save_episode_gif(scene, r, path)
    return r


SWEEP_LAMBDAS = (0.1, 1.0, 10.0, 100.0)
SWEEP_SIGMAS = (0.5, 1.0, 2.0)
SWEEP_NS = (64, 256, 1024)


def evaluate_config(cfg: MPPIConfig, scenes: list[Scene]) -> dict[str, float]:
    """Closed-loop MPPI on every scene with the same controller seed; rates, costs, ESS and timing"""
    n_success = n_collision = n_timeout = 0
    success_costs, success_steps, smoothness = [], [], []
    ess_sum = ms_sum = 0.0
    total_steps = 0
    for scene in scenes:
        r = run_episode(MPPI(cfg), scene)
        n_success += r["success"]
        n_collision += r["collision"]
        n_timeout += r["timeout"]
        if r["success"]:
            st = scene_to_torch(scene)
            p = torch.as_tensor(r["trajectory"][1:, :2])
            u = torch.as_tensor(r["inputs"])
            success_costs.append(step_cost(p, u, st.goal, st.obstacles).sum().item())
            success_steps.append(r["steps"])
        if r["steps"] >= 2:
            du = np.diff(r["inputs"], axis=0)  # u_t - u_{t-1}, [T-1, 2]
            smoothness.append(float(np.mean(np.sum(du**2, axis=1))))
        ess_sum += r["mean_ess"] * r["steps"]
        ms_sum += r["ms_per_step"] * r["steps"]
        total_steps += r["steps"]

    n = len(scenes)
    mean_ess = ess_sum / total_steps
    return {
        "success_rate": n_success / n,
        "collision_rate": n_collision / n,
        "timeout_rate": n_timeout / n,
        "mean_cost_success": float(np.mean(success_costs)) if success_costs else math.nan,
        "mean_steps_success": float(np.mean(success_steps)) if success_steps else math.nan,
        "smoothness": float(np.mean(smoothness)) if smoothness else math.nan,  # mean ||u_t - u_{t-1}||^2
        "mean_ess": mean_ess,
        "ess_over_n": mean_ess / cfg.N,
        "ms_per_step": ms_sum / total_steps,
    }



COST_TOL = 0.01  # tuning rule: mean costs within 1% count as equal
SEED_LAMBDAS = (0.1, 1.0, 10.0)
SUMMARY_METRICS = ("success_rate", "collision_rate", "mean_cost_success", "smoothness", "mean_ess")


def _best(rows: list[dict]) -> dict:
    """Tuning rule: highest success rate; if mean cost is within COST_TOL of the lowest, the smoother; else the cheaper"""
    top = max(r["success_rate"] for r in rows)
    candidates = [r for r in rows if r["success_rate"] == top]
    costed = [r for r in candidates if not math.isnan(r["mean_cost_success"])]
    if not costed:
        return candidates[0]
    c_min = min(r["mean_cost_success"] for r in costed)
    close = [r for r in costed if r["mean_cost_success"] <= (1.0 + COST_TOL) * c_min]
    return min(close, key=lambda r: r["smoothness"])


def _write_csv(rows: list[dict], name: str) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / name
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    print(f"saved {out}")


def _print_summary(rows: list[dict], param: str) -> None:
    """Mean +- std [min, max] over MPPI seeds of the summary metrics, per value of param"""
    for value in dict.fromkeys(r[param] for r in rows):
        print(f"{param} = {value}")
        for m in SUMMARY_METRICS:
            v = np.array([r[m] for r in rows if r[param] == value])
            std = v.std(ddof=1) if len(v) > 1 else 0.0
            print(f"  {m:18s} {v.mean():9.3f} +- {std:8.3f}  [{v.min():.3f}, {v.max():.3f}]")


def sweep(fixed_lam: float | None = None, seeds: tuple[int, ...] = (0,)) -> None:
    """Tune lambda (unless fixed), then sigma, then N on the tuning scenes, averaging each config over MPPI seeds"""
    import matplotlib.pyplot as plt

    scenes = [make_scene(s) for s in TUNE_SEEDS]
    base = MPPIConfig()
    seed_rows, cache = [], {}

    def run(stage: str, cfg: MPPIConfig) -> dict:
        per_seed = []
        params = {"stage": stage, "lam": cfg.lam, "sigma": cfg.sigma, "N": cfg.N, "n_iters": cfg.n_iters}
        for seed in seeds:
            key = (cfg.lam, cfg.sigma, cfg.N, cfg.n_iters, seed)
            if key not in cache:
                cache[key] = evaluate_config(replace(cfg, seed=seed), scenes)
            per_seed.append({**params, "mppi_seed": seed, **cache[key]})
        seed_rows.extend(per_seed)
        row = dict(params)
        row.update({m: float(np.mean([r[m] for r in per_seed])) for m in cache[key]})
        print(
            f"{stage:12s} lam {cfg.lam:6.1f} sigma {cfg.sigma:3.1f} N {cfg.N:5d} x {cfg.n_iters} | "
            f"success {row['success_rate']:.2f} collision {row['collision_rate']:.2f} "
            f"timeout {row['timeout_rate']:.2f} | cost {row['mean_cost_success']:8.1f} | "
            f"smooth {row['smoothness']:.3f} | "
            f"ESS {row['mean_ess']:7.2f} ({row['ess_over_n']:.3f} N) | {row['ms_per_step']:.2f} ms/step"
        )
        return row

    print(
        f"sweep on {len(scenes)} tuning scenes (seeds {TUNE_SEEDS.start}-{TUNE_SEEDS.stop - 1}), "
        f"MPPI seeds {list(seeds)}, means over seeds"
    )
    lam_rows = []
    if fixed_lam is None:
        lam_rows = [run("lambda", replace(base, lam=lam)) for lam in SWEEP_LAMBDAS]
        lam = _best(lam_rows)["lam"]
    else:
        lam = fixed_lam
    sigma_rows = [run("sigma", replace(base, lam=lam, sigma=s)) for s in SWEEP_SIGMAS]
    sigma_main = _best(sigma_rows)["sigma"]
    # The expert shares lambda and sigma; if the rule disagrees between sizes, the expert-size pick wins
    expert = replace(base, lam=lam, N=EXPERT_CONFIG.N, n_iters=EXPERT_CONFIG.n_iters)
    sigma_expert_rows = [run("sigma_expert", replace(expert, sigma=s)) for s in SWEEP_SIGMAS]
    sigma_expert = _best(sigma_expert_rows)["sigma"]
    sigma = sigma_expert
    print(
        f"sigma: rule picks {sigma_main} at N = {base.N}, {sigma_expert} at expert size "
        f"({'agree' if sigma_main == sigma_expert else 'disagree, expert-size pick wins'}) -> {sigma}"
    )
    n_rows = [run("N", replace(base, lam=lam, sigma=sigma, N=n)) for n in SWEEP_NS]
    print(
        f"chosen: lam {lam}{' (fixed)' if fixed_lam is not None else ''}, sigma {sigma}; "
        f"N stays {base.N} (rule pick from the N stage: {_best(n_rows)['N']})"
    )

    _write_csv(seed_rows, "mppi_sweep.csv" if fixed_lam is None else f"mppi_sweep_lam{fixed_lam:g}.csv")
    if len(seeds) > 1:
        for stage, param in (("lambda", "lam"), ("sigma", "sigma"), ("sigma_expert", "sigma"), ("N", "N")):
            stage_rows = [r for r in seed_rows if r["stage"] == stage]
            if stage_rows:
                print(f"\n{stage} stage: mean +- std [min, max] over MPPI seeds {list(seeds)}")
                _print_summary(stage_rows, param)

    if not lam_rows:
        return
    lams = [r["lam"] for r in lam_rows]
    fig, (ax_s, ax_e) = plt.subplots(1, 2, figsize=(2 * PANEL_SIZE, PANEL_SIZE * 0.85), layout="constrained")
    ax_s.plot(lams, [r["success_rate"] for r in lam_rows], "o-", color=PALETTE[0])
    ax_s.set_ylim(-0.05, 1.05)
    ax_s.set_ylabel("success rate")
    ax_s.set_title(f"(a) success rate ($N$ = {base.N}, $\\sigma$ = {base.sigma})")
    ax_e.plot(lams, [r["mean_ess"] for r in lam_rows], "o-", color=PALETTE[0])
    ax_e.axhline(base.N, color=COLOR_TRAJ, linestyle=":", linewidth=1.0)
    ax_e.text(lams[0], base.N * 0.75, f"$N$ = {base.N}", va="top", fontsize=9)
    ax_e.set_yscale("log")
    ax_e.set_ylabel("mean ESS")
    ax_e.set_title("(b) effective sample size")
    for ax in (ax_s, ax_e):
        ax.set_xscale("log")
        ax.set_xlabel(r"temperature $\lambda$")
    save_figure(fig, "mppi_sweep")


def lambda_seed_sweep(seeds: tuple[int, ...] = (0, 1, 2)) -> None:
    """Lambda sweep repeated over several MPPI seeds on the tuning scenes, with mean and spread per lambda"""
    scenes = [make_scene(s) for s in TUNE_SEEDS]
    base = MPPIConfig()
    rows = []
    for lam in SEED_LAMBDAS:
        for seed in seeds:
            cfg = replace(base, lam=lam, seed=seed)
            rows.append({"lam": lam, "mppi_seed": seed, "sigma": cfg.sigma, "N": cfg.N, **evaluate_config(cfg, scenes)})
            r = rows[-1]
            print(
                f"lam {lam:5.1f} seed {seed} | success {r['success_rate']:.2f} collision {r['collision_rate']:.2f} | "
                f"cost {r['mean_cost_success']:7.1f} | smooth {r['smoothness']:.3f} | ESS {r['mean_ess']:6.2f}"
            )
    _write_csv(rows, "mppi_lambda_seeds.csv")
    print(f"\nmean +- std [min, max] over MPPI seeds {list(seeds)}, {len(scenes)} tuning scenes")
    _print_summary(rows, "lam")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", action="store_true", help="tune lambda, sigma and N on the tuning scenes")
    parser.add_argument("--lambda", dest="lam", type=float, default=None, help="fix lambda in --sweep instead of tuning it")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="MPPI seeds for --sweep")
    parser.add_argument("--lambda-seeds", action="store_true", help="lambda sweep over MPPI seeds 0, 1, 2")
    args = parser.parse_args()

    setup_style()
    if args.lambda_seeds:
        lambda_seed_sweep()
    elif args.sweep:
        sweep(fixed_lam=args.lam, seeds=tuple(args.seeds))
    else:
        plot_one_step()
        run_five_scenes()
        make_gif(0)
