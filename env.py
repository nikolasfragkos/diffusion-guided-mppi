"""2D double-integrator environment with circular obstacles"""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import matplotlib as mpl
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon

DT = 0.1  # s
U_MAX = 2.0  # m/s^2, per axis
WORLD = 10.0  # m, side of the square world [0, WORLD]^2
H = 16  # planning horizon, steps
MAX_STEPS = 150  # episode length, steps
GOAL_TOL = 0.3  # m, success radius

# Scene generation
N_OBS_MIN, N_OBS_MAX = 3, 5
R_MIN, R_MAX = 0.5, 1.2  # m, obstacle radius
BLOCK_T = (0.35, 0.65)  # fraction along start->goal of the blocking obstacle
BLOCK_OFFSET = 0.3  # m, max perpendicular offset of the blocking obstacle
OBS_T = (0.2, 0.8)  # fraction along start->goal of the other obstacles
OBS_OFFSET = 2.5  # m, max perpendicular offset of the other obstacles
CLEARANCE = 0.5  # m, min gap between an obstacle edge and the start or goal
MIN_GAP = 0.4  # m, min gap between the edges of two obstacles
BORDER_MARGIN = 0.2  # m, min gap between an obstacle edge and the world border
MAX_TRIES = 100  # attempts per obstacle before restarting the scene
MAX_SCENE_TRIES = 100  # scene restarts before giving up

# Scene seed ranges, pairwise disjoint
FIGURE_SEEDS = range(0, 5)  # figures and GIFs
TUNE_SEEDS = range(1000, 1020)  # lambda and sigma tuning
TEST_SEEDS = range(10_000, 10_200)  # final evaluation, never tuned on
TRAIN_SEEDS = range(20_000, 21_000)  # training demonstrations
E3_SEEDS = range(30_000, 30_210)  # E3 controller seeds only, its scenes come from an offset
E6_TEST_SEEDS = range(40_000, 40_200)  # E6 gap scenes: final evaluation, never tuned on
E6_TRAIN_SEEDS = range(50_000, 51_000)  # E6 training demonstrations
E6_TUNE_SEEDS = range(60_000, 60_050)  # E6 tuning
SEED_RANGES = {
    "FIGURE_SEEDS": FIGURE_SEEDS,
    "TUNE_SEEDS": TUNE_SEEDS,
    "TEST_SEEDS": TEST_SEEDS,
    "TRAIN_SEEDS": TRAIN_SEEDS,
    "E3_SEEDS": E3_SEEDS,
    "E6_TEST_SEEDS": E6_TEST_SEEDS,
    "E6_TRAIN_SEEDS": E6_TRAIN_SEEDS,
    "E6_TUNE_SEEDS": E6_TUNE_SEEDS,
}


def _check_seed_ranges() -> None:
    names = list(SEED_RANGES)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared = set(SEED_RANGES[a]) & set(SEED_RANGES[b])
            if shared:
                raise ValueError(f"{a} and {b} overlap: seeds {min(shared)}-{max(shared)}")


_check_seed_ranges()

# PD baseline that ignores obstacles
KP = 1.0  # 1/s^2
KD = 2.0  # 1/s, 2*sqrt(KP) for critical damping

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DATA_DIR = Path(__file__).resolve().parent / "data"  # demonstration datasets

# Plot style
PALETTE = ("#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd")  # trajectory colors: blue, green, orange, purple
COLOR_TRAJ = PALETTE[0]
COLOR_OBSTACLE = "#c44e52"
COLOR_OBSTACLE_EDGE = "#7a2a2d"
COLOR_START = "black"
COLOR_GOAL = "black"
COLOR_LINE = "#b5b5b5"  # straight start->goal line
COLOR_COLLISION = "#d62728"
COLOR_REFERENCE = "black"  # reference lines in result plots (expert)
COLOR_SAMPLE = "#8c8c8c"  # Gaussian MPPI samples
CMAP_DENSITY = "viridis"  # 2D histograms of visited positions
FRAME_WIDTH = 0.6  # pt, axes frame, ticks and legend box
TICK_STEP = 2.0  # m
HEADING_LENGTH = 1.0  # m, arrow of the initial heading
ROBOT_LENGTH, ROBOT_WIDTH = 0.5, 0.34  # m, triangle of the unicycle in the GIFs
LEVEL_ALPHA = 0.35  # level sets of the distance map in the GIFs
XLABEL = "$x$ (m)"
YLABEL = "$y$ (m)"
PANEL_SIZE = 3.0  # in, side of one scene panel
SAVE_DPI = 200
STYLE_RC = {
    "font.family": "serif",
    "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,  # cmr10 has no minus glyph
    "text.usetex": False,
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.edgecolor": "black",
    "axes.linewidth": FRAME_WIDTH,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.grid": False,
    "axes.prop_cycle": mpl.cycler(color=PALETTE),
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.width": FRAME_WIDTH,
    "ytick.major.width": FRAME_WIDTH,
    "patch.linewidth": FRAME_WIDTH,  # legend box edge
    "legend.frameon": True,
    "legend.fancybox": False,
    "legend.edgecolor": "black",
    "legend.facecolor": "white",
    "legend.framealpha": 1.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": SAVE_DPI,
    "pdf.fonttype": 42,  # embed TrueType fonts in the PDF
}


@dataclass(frozen=True)
class Robot:
    """Dynamics, input limits and episode length of one robot; positions are the first two states"""

    name: str
    step: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]  # ([N, 4] states, [N, 2] inputs) -> [N, 4]
    u_max: tuple[float, float]  # limit of each input
    max_steps: int  # episode length, steps
    speed: Callable[[np.ndarray], float]  # state [4] -> m/s


@dataclass
class Scene:
    """Start, goal and obstacles of one episode; the robot starts at rest at start"""

    start: np.ndarray  # [2] position, m
    goal: np.ndarray  # [2] position, m
    obstacles: np.ndarray  # [M, 3] rows (cx, cy, r), or [M, 5] rows (cx, cy, r, hx, hy) with a core box of half sizes hx, hy, m
    seed: int

    @property
    def robot(self) -> Robot:
        return DOUBLE_INTEGRATOR

    @property
    def dist(self) -> Callable[[torch.Tensor], torch.Tensor] | None:
        """Distance to the goal [..., 2] -> [...] used by the cost; None: straight-line distance"""
        return None

    def initial_state(self) -> np.ndarray:
        """[4] state at rest at start"""
        return np.concatenate([self.start, np.zeros(2)])


def _valid_obstacle(
    center: np.ndarray, r: float, placed: list[np.ndarray], start: np.ndarray, goal: np.ndarray
) -> bool:
    """Check the border margin, the clearance to start and goal, and the gap to placed obstacles"""
    if np.any(center - r < BORDER_MARGIN) or np.any(center + r > WORLD - BORDER_MARGIN):
        return False
    if any(np.linalg.norm(center - p) - r < CLEARANCE for p in (start, goal)):
        return False
    return all(np.linalg.norm(center - o[:2]) - r - o[2] >= MIN_GAP for o in placed)


def _sample_scene(
    rng: np.random.Generator,
    seed: int,
    n_obs: tuple[int, int] = (N_OBS_MIN, N_OBS_MAX),
    r_range: tuple[float, float] = (R_MIN, R_MAX),
) -> Scene | None:
    """One attempt at a full scene, or None if an obstacle can't be placed; n_obs includes both ends"""
    start = np.array([rng.uniform(0.5, 1.5), rng.uniform(1.0, 9.0)])
    goal = np.array([rng.uniform(8.5, 9.5), rng.uniform(1.0, 9.0)])

    seg = goal - start
    normal = np.array([-seg[1], seg[0]]) / np.linalg.norm(seg)

    count = int(rng.integers(n_obs[0], n_obs[1] + 1))
    placed: list[np.ndarray] = []
    for i in range(count):
        t_range, max_offset = (BLOCK_T, BLOCK_OFFSET) if i == 0 else (OBS_T, OBS_OFFSET)
        for _ in range(MAX_TRIES):
            r = rng.uniform(*r_range)
            t = rng.uniform(*t_range)
            center = start + t * seg + rng.uniform(-max_offset, max_offset) * normal
            if _valid_obstacle(center, r, placed, start, goal):
                placed.append(np.array([center[0], center[1], r]))
                break
        else:
            return None

    return Scene(start=start, goal=goal, obstacles=np.array(placed), seed=seed)


def make_scene(
    seed: int, n_obs: tuple[int, int] = (N_OBS_MIN, N_OBS_MAX), r_range: tuple[float, float] = (R_MIN, R_MAX)
) -> Scene:
    """Sample a scene that depends only on its seed (and the count and radius ranges), restarting from the same generator if needed"""
    rng = np.random.default_rng(seed)
    for _ in range(MAX_SCENE_TRIES):
        scene = _sample_scene(rng, seed, n_obs, r_range)
        if scene is not None:
            return scene
    raise RuntimeError(f"seed {seed}: no valid scene in {MAX_SCENE_TRIES} attempts")


def rotate_scene(scene: Scene) -> Scene:
    """The scene rotated 90 degrees counter-clockwise about the world centre, (x, y) -> (WORLD - y, x); radii and seed kept"""

    def rot(xy: np.ndarray) -> np.ndarray:
        return np.stack([WORLD - xy[..., 1], xy[..., 0]], axis=-1)

    obstacles = np.column_stack([rot(scene.obstacles[:, :2]), scene.obstacles[:, 2]])
    return Scene(start=rot(scene.start), goal=rot(scene.goal), obstacles=obstacles, seed=scene.seed)


def symmetric_scene(offset: float = 0.0) -> Scene:
    """Hand-made scene, mirror-symmetric about y = 5 when offset = 0; offset shifts the blocker in y"""
    start, goal = np.array([1.0, 5.0]), np.array([9.0, 5.0])
    obstacles = np.array([[5.0, 5.0 + offset, 1.0], [7.0, 8.0, 0.6], [7.0, 2.0, 0.6]])  # blocker first
    for i, (cx, cy, r) in enumerate(obstacles):
        if not _valid_obstacle(np.array([cx, cy]), r, list(obstacles[:i]), start, goal):
            raise ValueError(f"symmetric_scene(offset={offset}): obstacle {i} breaks the border, clearance or gap rule")
    return Scene(start=start, goal=goal, obstacles=obstacles, seed=-1)


@dataclass
class SceneTensors:
    """A scene as float32 tensors on one device"""

    x0: torch.Tensor  # [4] initial state
    start: torch.Tensor  # [2]
    goal: torch.Tensor  # [2]
    obstacles: torch.Tensor  # [M, 3] or [M, 5], as Scene.obstacles
    dist: Callable[[torch.Tensor], torch.Tensor] | None = None  # as Scene.dist


def scene_to_torch(scene: Scene, device: torch.device | str = "cpu") -> SceneTensors:
    """Convert a Scene to float32 tensors on device"""
    def as_t(a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    return SceneTensors(
        x0=as_t(scene.initial_state()),
        start=as_t(scene.start),
        goal=as_t(scene.goal),
        obstacles=as_t(scene.obstacles),
        dist=scene.dist,
    )


def step(x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Advance [N, 4] states by one step under [N, 2] controls held constant over DT"""
    u = u.clamp(-U_MAX, U_MAX)
    p, v = x[:, :2], x[:, 2:]
    # Exact zero-order-hold discretization: x' = A x + B u
    p_next = p + v * DT + 0.5 * DT**2 * u
    v_next = v + u * DT
    return torch.cat([p_next, v_next], dim=1)


def _double_integrator_speed(x: np.ndarray) -> float:
    return float(np.linalg.norm(x[2:]))


DOUBLE_INTEGRATOR = Robot("double integrator", step, (U_MAX, U_MAX), MAX_STEPS, _double_integrator_speed)


def rollout(
    x0: torch.Tensor, U: torch.Tensor, step_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = step
) -> torch.Tensor:
    """Simulate [N, H, 2] control sequences from x0 ([4] or [N, 4]) with step_fn and return states [N, H+1, 4]"""
    n, horizon, _ = U.shape
    x = x0.expand(n, -1)  # [4] or [N, 4] -> [N, 4], no copy
    states = [x]
    for k in range(horizon):
        x = step_fn(x, U[:, k])
        states.append(x)
    return torch.stack(states, dim=1)


def in_collision(p: torch.Tensor, obstacles: torch.Tensor, margin: float = 0.0) -> torch.Tensor:
    """True where a [..., 2] point is inside an obstacle inflated by margin or outside the world"""
    centers = obstacles[:, :2]  # [M, 2]
    radii = obstacles[:, 2] + margin  # [M]
    diff = p.unsqueeze(-2) - centers  # [..., 1, 2] - [M, 2] -> [..., M, 2]
    if obstacles.shape[1] == 5:
        diff = (diff.abs() - obstacles[:, 3:]).clamp(min=0.0)  # offset from the core box, 0 inside it
    dist2 = (diff**2).sum(dim=-1)  # [..., M]
    hit = (dist2 < radii**2).any(dim=-1)  # [...]
    outside = ((p < 0.0) | (p > WORLD)).any(dim=-1)  # [...]
    return hit | outside


def core_offset(p: np.ndarray, obstacles: np.ndarray) -> np.ndarray:
    """[M, 2] per-axis distance of a point [2] from each obstacle's core (center or box), as in in_collision; edge distance = norm - r"""
    q = np.abs(p - obstacles[:, :2])
    return np.maximum(q - obstacles[:, 3:], 0.0) if obstacles.shape[1] == 5 else q


def pd_control(x: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """PD law toward goal that ignores obstacles, scaled down as a vector to stay within U_MAX"""
    u = KP * (goal - x[..., :2]) - KD * x[..., 2:]
    scale = (u.abs().amax(dim=-1, keepdim=True) / U_MAX).clamp(min=1.0)
    return u / scale


def run_pd(scene: Scene, device: torch.device | str = "cpu") -> tuple[torch.Tensor, str]:
    """Run the PD baseline and return the [T, 4] trajectory and "success", "collision" or "timeout\""""
    st = scene_to_torch(scene, device)
    x = st.x0.unsqueeze(0)  # [1, 4]
    traj = [x[0]]
    outcome = "timeout"
    for _ in range(MAX_STEPS):
        x = step(x, pd_control(x, st.goal))
        traj.append(x[0])
        if in_collision(x[:, :2], st.obstacles).item():
            outcome = "collision"
            break
        if torch.linalg.norm(x[0, :2] - st.goal) < GOAL_TOL:
            outcome = "success"
            break
    return torch.stack(traj), outcome


def run_episode(controller: Any, scene: Scene, record: bool = False) -> dict[str, Any]:
    """Run a controller with reset(scene) and act(state) -> u in closed loop until success, collision or timeout"""
    st = scene_to_torch(scene)
    robot = scene.robot
    u_max = torch.tensor(robot.u_max)
    controller.reset(scene)
    x = st.x0
    traj, inputs, ess, ms, debug = [x], [], [], [], []
    collision = success = False
    for _ in range(robot.max_steps):
        t0 = time.perf_counter()
        u = controller.act(x.numpy())
        ms.append(1e3 * (time.perf_counter() - t0))
        u = torch.as_tensor(u, dtype=torch.float32).clamp(-u_max, u_max)
        x = robot.step(x[None], u[None])[0]
        traj.append(x)
        inputs.append(u)

        dbg = getattr(controller, "debug", {})
        if "ess" in dbg:
            ess.append(float(dbg["ess"]))
        if record:
            debug.append({k: v.detach().cpu().clone() if torch.is_tensor(v) else v for k, v in dbg.items()})

        if in_collision(x[:2], st.obstacles).item():
            collision = True
            break
        if torch.linalg.norm(x[:2] - st.goal).item() < GOAL_TOL:
            success = True
            break

    result = {
        "trajectory": torch.stack(traj).numpy(),  # [T+1, 4]
        "inputs": torch.stack(inputs).numpy(),  # [T, 2]
        "success": success,
        "collision": collision,
        "timeout": not (success or collision),
        "steps": len(inputs),
        "mean_ess": float(np.mean(ess)) if ess else None,
        "ms": ms,  # act() time of every step
        "ms_per_step": float(np.mean(ms)),
    }
    if record:
        result["debug"] = debug
    return result


def setup_style() -> None:
    """Select the Agg backend and apply the shared rcParams"""
    mpl.use("Agg")
    mpl.rcParams.update(STYLE_RC)


def _bar_outline(center: np.ndarray, r: float, half: np.ndarray) -> np.ndarray:
    """[K, 2] outline of a core box with half sizes half [2], grown by r on every side"""
    angle = np.linspace(0.0, 2.0 * np.pi, 201)[:-1]
    arc = np.column_stack([np.cos(angle), np.sin(angle)])
    return center + np.where(arc >= 0.0, half, -half) + r * arc  # one quarter circle around each corner of the box


def plot_scene(ax: Axes, scene: Scene) -> None:
    """Draw obstacles, straight start->goal line, start and goal on ax; the axes frame is the world border"""
    style = {"facecolor": COLOR_OBSTACLE, "edgecolor": COLOR_OBSTACLE_EDGE, "linewidth": 0.6, "zorder": 2}
    for row in scene.obstacles:
        center, r, half = row[:2], row[2], row[3:]  # half is empty for rows (cx, cy, r)
        ax.add_patch(Polygon(_bar_outline(center, r, half), **style) if np.any(half > 0) else Circle(center, r, **style))
    ax.plot(
        *np.stack([scene.start, scene.goal]).T,
        linestyle=":", linewidth=1.0, color=COLOR_LINE, zorder=1.5, label="start-goal line",
    )
    ax.plot(*scene.start, "o", markersize=6, color=COLOR_START, zorder=5, label="start")
    ax.plot(
        *scene.goal, "*", markersize=12, markerfacecolor=COLOR_GOAL,
        markeredgecolor="white", markeredgewidth=0.8, zorder=5, label="goal",
    )

    ax.set_xlim(0.0, WORLD)
    ax.set_ylim(0.0, WORLD)
    ax.set_aspect("equal")
    ticks = np.arange(0.0, WORLD + TICK_STEP / 2, TICK_STEP)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)


def plot_trajectory(ax: Axes, traj: np.ndarray | torch.Tensor, **kwargs) -> Line2D:
    """Draw a [T, 4] or [T, 2] trajectory as a line; kwargs override the default style"""
    if isinstance(traj, torch.Tensor):
        traj = traj.detach().cpu().numpy()
    style = {
        "color": COLOR_TRAJ,
        "linewidth": 1.5,
        "solid_capstyle": "round",
        "solid_joinstyle": "round",
        "zorder": 4,
    }
    style.update(kwargs)
    traj = np.asarray(traj)
    (line,) = ax.plot(traj[:, 0], traj[:, 1], **style)
    return line


def mark_collision(ax: Axes, p: np.ndarray | torch.Tensor) -> None:
    """Red x with a white outline at a collision point [2]"""
    from matplotlib import patheffects

    ax.plot(
        *np.asarray(p, dtype=float)[:2], "x", color=COLOR_COLLISION, markersize=8, markeredgewidth=2.0,
        path_effects=[patheffects.withStroke(linewidth=4.0, foreground="white")], zorder=6, label="collision",
    )


def scene_figure(scenes: list[Scene], titles: list[str]):
    """One row of scene panels with subfigure titles and axis labels; call setup_style() first"""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, len(scenes), figsize=(PANEL_SIZE * len(scenes), PANEL_SIZE + 0.4), layout="constrained"
    )
    for k, (ax, scene, title) in enumerate(zip(axes, scenes, titles)):
        plot_scene(ax, scene)
        ax.set_title(f"({chr(ord('a') + k)}) {title}")
        ax.set_xlabel(XLABEL)
    axes[0].set_ylabel(YLABEL)
    return fig, axes


def add_legend(axes, names: list[str]) -> None:
    """Legend in the first panel with the named entries found in any panel"""
    found = {}
    for ax in axes:
        for h, label in zip(*ax.get_legend_handles_labels()):
            found.setdefault(label, h)
    names = [n for n in names if n in found]
    axes[0].legend([found[n] for n in names], names, loc="upper left")


def save_figure(fig, name: str, suffixes: tuple[str, ...] = (".png",)) -> None:
    """Save fig as results/<name><suffix> for each suffix"""
    RESULTS_DIR.mkdir(exist_ok=True)
    for suffix in suffixes:
        out = RESULTS_DIR / f"{name}{suffix}"
        fig.savefig(out, bbox_inches="tight")
        print(f"saved {out}")


OOD_CONDITIONS = {  # E2 scene conditions: name -> scene for a seed
    "nominal": lambda seed: make_scene(seed),
    "many": lambda seed: make_scene(seed, n_obs=(8, 8)),
    "large": lambda seed: make_scene(seed, r_range=(1.2, 1.8)),
    "rotated": lambda seed: rotate_scene(make_scene(seed)),
}
OOD_FIGURE_SEED = TEST_SEEDS[0]
OOD_TOP = 4  # most often out-of-range features printed per condition


def ood_report(demos: Path = DATA_DIR / "demos.npz") -> None:
    """Regression check of the scenes against the demonstrations, then E2 conditions on the test seeds against the training range"""
    from obs import OBS_NAMES, encode_obs  # imported here: obs imports this module

    d = np.load(demos)
    first = np.flatnonzero(d["step"] == 0)  # first stored pair of every episode
    max_diff = max(
        np.abs(encode_obs(d["state"][i], make_scene(int(d["scene_seed"][d["episode"][i]]))) - d["obs"][i]).max()
        for i in first
    )
    print(f"regression: {len(first)} episodes of {demos.name}, max |encode_obs - stored obs| at step 0: {max_diff:.2e}")

    lo, hi = d["obs"].min(axis=0), d["obs"].max(axis=0)  # training range per feature, all pairs
    print(f"training range from {len(d['obs'])} observations; initial observation at rest at the start")
    for name, make in OOD_CONDITIONS.items():
        scenes = [make(s) for s in TEST_SEEDS]
        counts = [len(sc.obstacles) for sc in scenes]
        radii = np.concatenate([sc.obstacles[:, 2] for sc in scenes])
        start = np.mean([sc.start for sc in scenes], axis=0)
        goal = np.mean([sc.goal for sc in scenes], axis=0)
        obs = np.stack([encode_obs(np.array([*sc.start, 0.0, 0.0], dtype=np.float32), sc) for sc in scenes])
        out = (obs < lo) | (obs > hi)  # [scenes, 18]
        share = out.any(axis=1).mean()
        per_feature = out.mean(axis=0)
        top = [k for k in np.argsort(-per_feature, kind="stable")[:OOD_TOP] if per_feature[k] > 0]
        top_text = ", ".join(f"{OBS_NAMES[k]} {per_feature[k]:.1%}" for k in top) or "-"
        print(
            f"{name:<8} obstacles {min(counts)}-{max(counts)}  radius {radii.min():.2f}-{radii.max():.2f} m  "
            f"mean start ({start[0]:.2f}, {start[1]:.2f})  mean goal ({goal[0]:.2f}, {goal[1]:.2f})  "
            f"out of range {share:6.1%}  most often: {top_text}"
        )

    setup_style()
    fig, axes = scene_figure([make(OOD_FIGURE_SEED) for make in OOD_CONDITIONS.values()], list(OOD_CONDITIONS))
    add_legend(axes, ["start", "goal", "start-goal line"])
    save_figure(fig, "e2_scenes", (".png", ".pdf"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Environment checks, scene figures and the E2 scene conditions")
    parser.add_argument("--ood", action="store_true", help="E2 scene conditions against the training range, results/e2_scenes.png")
    args = parser.parse_args()
    if args.ood:
        ood_report()
        raise SystemExit

    # Dynamics check: u = (1, 0) for 10 steps from rest gives p_x = 0.5*u*t^2 = 0.5 m, v_x = u*t = 1 m/s
    n_check = 10
    U_check = torch.tensor([1.0, 0.0]).repeat(1, n_check, 1)  # [1, 10, 2]
    X_check = rollout(torch.zeros(4), U_check)  # [1, 11, 4]
    t_end = n_check * DT
    px, vx = X_check[0, -1, 0].item(), X_check[0, -1, 2].item()
    print(f"p_x = {px:.7f} m, expected {0.5 * t_end**2:.7f}, abs error {abs(px - 0.5 * t_end**2):.2e}")
    print(f"v_x = {vx:.7f} m/s, expected {t_end:.7f}, abs error {abs(vx - t_end):.2e}")

    setup_style()
    seeds = range(5)
    scenes = [make_scene(s) for s in seeds]

    fig, axes = scene_figure(scenes, [f"seed {s}" for s in seeds])
    add_legend(axes, ["start", "goal", "start-goal line"])
    save_figure(fig, "scenes", (".png", ".pdf"))

    # PD baseline that ignores obstacles
    results = [run_pd(scene) for scene in scenes]
    fig, axes = scene_figure(scenes, [f"seed {s}, {outcome}" for s, (_, outcome) in zip(seeds, results)])
    for ax, seed, (traj, outcome) in zip(axes, seeds, results):
        plot_trajectory(ax, traj, label="PD trajectory")
        if outcome == "collision":
            mark_collision(ax, traj[-1])
        print(f"seed {seed}: {outcome} after {len(traj) - 1} steps")
    add_legend(axes, ["start", "goal", "PD trajectory", "collision"])
    save_figure(fig, "pd_baseline")
