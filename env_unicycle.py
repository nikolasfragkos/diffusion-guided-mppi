"""Unicycle with a minimum speed and scenes with a wall that has one or two narrow gaps"""

import argparse
import heapq
import math
from dataclasses import dataclass, replace
from functools import cached_property, partial

import numpy as np
import torch
from matplotlib.axes import Axes

from cost import SAFETY_MARGIN
from env import (
    BORDER_MARGIN,
    CMAP_DENSITY,
    COLOR_SAMPLE,
    COLOR_START,
    DT,
    E6_TEST_SEEDS,
    E6_TUNE_SEEDS,
    GOAL_TOL,
    HEADING_LENGTH,
    MAX_SCENE_TRIES,
    MAX_TRIES,
    PALETTE,
    WORLD,
    Robot,
    Scene,
    in_collision,
    mark_collision,
    plot_trajectory,
    rollout,
    rotate_scene,
    run_episode,
    save_figure,
    scene_figure,
    scene_to_torch,
    setup_style,
)

A_MAX = 2.0  # m/s^2
OMEGA_MAX = 1.0  # rad/s
V_MIN, V_MAX = 1.0, 2.0  # m/s, the robot can't stop
E6_MAX_STEPS = 200  # episode length, steps

# Gap scenes, in a canonical frame with a vertical wall and the start on its left
WALL_X = (4.0, 6.0)  # m, wall position
WALL_ENDS = (-0.4, 10.4)  # m, the wall sticks out of the world on both sides
WALL_R = 0.4  # m, half thickness of the wall and radius of its round ends
N_GAPS = (1, 2)
GAP_Y = (1.0, 9.0)  # m, gap centers
GAP_SEPARATION = 3.0  # m, min distance between two gap centers
GAP_WIDTH = (0.6, 0.8)  # m, between the wall ends
START_X, GOAL_X = (0.7, 2.0), (8.0, 9.3)  # m
END_Y = (1.0, 9.0)  # m, start and goal
N_EXTRA = (2, 3)  # circles besides the wall
EXTRA_R = (0.4, 0.8)  # m
EXTRA_CLEARANCE = 0.6  # m, min gap between an extra circle's edge and the start or goal
EXTRA_WALL_GAP = 1.0  # m, min gap between an extra circle's edge and the wall
EXTRA_GAP = 0.9  # m, min gap between the edges of two extra circles
THETA_NOISE = 0.5  # rad, initial heading error

MAP_STEP = 0.1  # m, grid step of the distance map
LEVEL_STEP = 1.0  # m, distance between two level sets in the figure

WALL_CHECK_STEP = 0.01  # m, distance between the checked points on the wall's center line

FIGURE_SCENES = 4  # first test seeds in the figure
FIGURE_N = 64  # samples of alpha in the figure
EXPERT_NS = (8, 16, 64, 256)  # --expert: samples of alpha
CHUNKS_N = 50  # --chunks: policy chunks and Gaussian samples per scene
CHUNKS_SEED = 0  # --chunks: generator of every scene


def unicycle_step(x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Advance [N, 4] states (px, py, theta, v) by one step under [N, 2] inputs (a, omega) held constant over DT"""
    a = u[:, 0].clamp(-A_MAX, A_MAX)
    omega = u[:, 1].clamp(-OMEGA_MAX, OMEGA_MAX)
    px, py, theta, v = x.unbind(dim=1)
    v_next = (v + a * DT).clamp(V_MIN, V_MAX)
    ds = 0.5 * (v + v_next) * DT
    theta_mid = theta + 0.5 * omega * DT
    return torch.stack(
        [px + ds * torch.cos(theta_mid), py + ds * torch.sin(theta_mid), theta + omega * DT, v_next], dim=1
    )


def _unicycle_speed(x: np.ndarray) -> float:
    return float(x[3])


UNICYCLE = Robot("unicycle", unicycle_step, (A_MAX, OMEGA_MAX), E6_MAX_STEPS, _unicycle_speed)


MAP_SIZE = round(WORLD / MAP_STEP) + 1  # grid points per axis
MAP_MOVES = [(i, j, MAP_STEP * math.hypot(i, j)) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]


class DistanceMap:
    """Length of the shortest path to the goal around the obstacles grown by SAFETY_MARGIN, on a grid of step MAP_STEP"""

    def __init__(self, scene: Scene) -> None:
        axis = np.linspace(0.0, WORLD, MAP_SIZE)
        points = torch.as_tensor(np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1), dtype=torch.float32)
        obstacles = torch.as_tensor(scene.obstacles, dtype=torch.float32)
        self.blocked = in_collision(points, obstacles, margin=SAFETY_MARGIN).numpy()  # [MAP_SIZE, MAP_SIZE], index (x, y)
        reached = self._dijkstra(self._nearest(scene.goal))
        self.connected = bool(np.isfinite(reached[self._nearest(scene.start)]))
        self.values = torch.as_tensor(self._fill(reached), dtype=torch.float32)  # [MAP_SIZE, MAP_SIZE], m

    @staticmethod
    def _nearest(p: np.ndarray) -> tuple[int, int]:
        i, j = np.rint(p / MAP_STEP).astype(int)
        return int(i), int(j)

    def _dijkstra(self, goal: tuple[int, int]) -> np.ndarray:
        """Shortest path length from every free grid point to goal, inf where blocked or not connected"""
        # Dijkstra 1959, on flat lists with a blocked border of one point
        width = MAP_SIZE + 2
        blocked = np.pad(self.blocked, 1, constant_values=True).ravel().tolist()
        moves = [(i * width + j, length) for i, j, length in MAP_MOVES]
        dist = [math.inf] * len(blocked)
        source = (goal[0] + 1) * width + goal[1] + 1
        dist[source] = 0.0
        heap = [(0.0, source)]
        while heap:
            d, k = heapq.heappop(heap)
            if d > dist[k]:
                continue
            for offset, length in moves:
                n = k + offset
                if not blocked[n] and d + length < dist[n]:
                    dist[n] = d + length
                    heapq.heappush(heap, (dist[n], n))
        return np.array(dist).reshape(width, width)[1:-1, 1:-1]

    @staticmethod
    def _fill(values: np.ndarray) -> np.ndarray:
        """Give every point without a value its smallest neighbor plus the step length, one layer at a time"""
        n = MAP_SIZE
        while not np.isfinite(values).all():
            padded = np.pad(values, 1, constant_values=np.inf)
            best = np.min([padded[1 + i : n + 1 + i, 1 + j : n + 1 + j] + length for i, j, length in MAP_MOVES], axis=0)
            values = np.where(np.isfinite(values), values, best)
        return values

    def _cell(self, p: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Values at the four corners of the cell of p [..., 2] and the position in the cell; p is clamped to the world"""
        values = self.values.to(p.device)
        g = p.clamp(0.0, WORLD) / MAP_STEP
        i = g.floor().long().clamp(max=MAP_SIZE - 2)
        f = g - i
        ix, iy = i.unbind(dim=-1)
        return values[ix, iy], values[ix + 1, iy], values[ix, iy + 1], values[ix + 1, iy + 1], f[..., 0], f[..., 1]

    def __call__(self, p: torch.Tensor) -> torch.Tensor:
        """Bilinear interpolation at positions [..., 2] -> [...], m"""
        v00, v10, v01, v11, fx, fy = self._cell(p)
        return (1 - fx) * (1 - fy) * v00 + fx * (1 - fy) * v10 + (1 - fx) * fy * v01 + fx * fy * v11

    def descent(self, p: torch.Tensor) -> torch.Tensor:
        """Unit vectors [..., 2] of minus the gradient of the interpolation (zero where it vanishes)"""
        v00, v10, v01, v11, fx, fy = self._cell(p)
        gx = (1 - fy) * (v10 - v00) + fy * (v11 - v01)
        gy = (1 - fx) * (v01 - v00) + fx * (v11 - v10)
        return -torch.nn.functional.normalize(torch.stack([gx, gy], dim=-1), dim=-1)


@dataclass
class GapScene(Scene):
    """Scene of the unicycle: the wall segments between the gaps, then the extra circles; the robot starts at V_MIN along theta0"""

    theta0: float  # rad, initial heading
    gaps: list[tuple[float, float, float]]  # (x, y, width), m
    axis: int  # 0: vertical wall, 1: horizontal wall
    use_map: bool = True  # False: the cost uses the straight-line distance

    @property
    def robot(self) -> Robot:
        return UNICYCLE

    @cached_property
    def distance_map(self) -> DistanceMap:
        """Built once per scene"""
        return DistanceMap(self)

    @property
    def dist(self) -> DistanceMap | None:
        return self.distance_map if self.use_map else None

    def initial_state(self) -> np.ndarray:
        """[4] state at start with heading theta0 and speed V_MIN"""
        return np.array([*self.start, self.theta0, V_MIN])


def _sample_gap_centers(rng: np.random.Generator, n: int) -> np.ndarray | None:
    """n sorted gap centers along the wall, at least GAP_SEPARATION apart, or None after MAX_TRIES draws"""
    for _ in range(MAX_TRIES):
        y = np.sort(rng.uniform(*GAP_Y, size=n))
        if np.all(np.diff(y) >= GAP_SEPARATION):
            return y
    return None


def _wall_segments(wall_x: float, centers: np.ndarray, widths: np.ndarray) -> np.ndarray:
    """One row (cx, cy, r, hx, hy) per wall segment between the gaps, [K, 5]; the round ends touch the segment ends"""
    lows = np.r_[WALL_ENDS[0], centers + widths / 2]
    highs = np.r_[centers - widths / 2, WALL_ENDS[1]]
    return np.array([(wall_x, (lo + hi) / 2, WALL_R, 0.0, (hi - lo) / 2 - WALL_R) for lo, hi in zip(lows, highs)])


def _valid_extra(c: np.ndarray, r: float, wall_x: float, placed: list[np.ndarray], ends: tuple[np.ndarray, ...]) -> bool:
    """Check the gap to the wall strip, to the start and goal, and to the placed extra circles"""
    if abs(c[0] - wall_x) - WALL_R - r < EXTRA_WALL_GAP:
        return False
    if any(np.linalg.norm(c - p) - r < EXTRA_CLEARANCE for p in ends):
        return False
    return all(np.linalg.norm(c - o[:2]) - r - o[2] >= EXTRA_GAP for o in placed)


def _sample_gap_scene(rng: np.random.Generator, seed: int) -> GapScene | None:
    """One attempt at a full scene, or None if the gaps or an extra circle can't be placed"""
    wall_x = rng.uniform(*WALL_X)
    n_gaps = int(rng.integers(N_GAPS[0], N_GAPS[1] + 1))
    centers = _sample_gap_centers(rng, n_gaps)
    if centers is None:
        return None
    widths = rng.uniform(*GAP_WIDTH, size=n_gaps)
    start = np.array([rng.uniform(*START_X), rng.uniform(*END_Y)])
    goal = np.array([rng.uniform(*GOAL_X), rng.uniform(*END_Y)])

    extras: list[np.ndarray] = []
    for _ in range(int(rng.integers(N_EXTRA[0], N_EXTRA[1] + 1))):
        for _ in range(MAX_TRIES):
            r = rng.uniform(*EXTRA_R)
            c = rng.uniform(BORDER_MARGIN + r, WORLD - BORDER_MARGIN - r, size=2)
            if _valid_extra(c, r, wall_x, extras, (start, goal)):
                extras.append(np.array([*c, r, 0.0, 0.0]))
                break
        else:
            return None

    obstacles = np.concatenate([_wall_segments(wall_x, centers, widths), extras])  # wall first
    mirror, swap = rng.random(2) < 0.5

    def transform(p: np.ndarray) -> np.ndarray:
        """Canonical frame -> world, positions [..., 2]"""
        if mirror:
            p = np.stack([WORLD - p[..., 0], p[..., 1]], axis=-1)
        return p[..., ::-1].copy() if swap else p

    start, goal = transform(start), transform(goal)
    half = obstacles[:, 3:]
    obstacles = np.column_stack([transform(obstacles[:, :2]), obstacles[:, 2], half[:, ::-1] if swap else half])
    gap_xy = transform(np.column_stack([np.full(n_gaps, wall_x), centers]))
    to_goal = goal - start
    theta0 = math.atan2(to_goal[1], to_goal[0]) + rng.uniform(-THETA_NOISE, THETA_NOISE)
    return GapScene(
        start=start,
        goal=goal,
        obstacles=obstacles,
        seed=seed,
        theta0=theta0,
        gaps=[(float(x), float(y), float(w)) for (x, y), w in zip(gap_xy, widths)],
        axis=int(swap),
    )


def make_gap_scene(seed: int) -> GapScene:
    """Sample a gap scene that depends only on its seed, restarting from the same generator if a placement fails or no path leads to the goal"""
    rng = np.random.default_rng(seed)
    for _ in range(MAX_SCENE_TRIES):
        scene = _sample_gap_scene(rng, seed)
        if scene is not None and scene.distance_map.connected:
            return scene
    raise RuntimeError(f"seed {seed}: no valid scene in {MAX_SCENE_TRIES} attempts")


def rotate_gap_scene(scene: GapScene) -> GapScene:
    """The scene and the initial heading turned by 90 degrees counter-clockwise about the world center, as rotate_scene"""
    turned = rotate_scene(scene)  # start, goal, centers and radii
    return replace(
        scene,
        start=turned.start,
        goal=turned.goal,
        obstacles=np.column_stack([turned.obstacles, scene.obstacles[:, [4, 3]]]),  # hx and hy swap
        theta0=scene.theta0 + math.pi / 2,
        gaps=[(WORLD - y, x, w) for x, y, w in scene.gaps],
        axis=1 - scene.axis,
    )


def plot_heading(ax: Axes, scene: GapScene) -> None:
    """Arrow from the start along the initial heading"""
    tip = scene.start + HEADING_LENGTH * np.array([math.cos(scene.theta0), math.sin(scene.theta0)])
    ax.annotate(
        "", xy=tip, xytext=scene.start, zorder=5,
        arrowprops={"arrowstyle": "-|>", "color": COLOR_START, "linewidth": 1.2, "shrinkA": 0, "shrinkB": 0},
    )


def plot_levels(ax: Axes, scene: GapScene, top: float, alpha: float = 1.0):
    """Level sets of the distance map every LEVEL_STEP m, colored from 0 to top; returns a mappable for a colorbar"""
    axis = np.linspace(0.0, WORLD, MAP_SIZE)
    values = np.ma.masked_where(scene.distance_map.blocked, scene.distance_map.values.numpy())
    levels = np.arange(LEVEL_STEP, top + LEVEL_STEP / 2, LEVEL_STEP)
    return ax.contour(axis, axis, values.T, levels=levels, cmap=CMAP_DENSITY, linewidths=0.7, alpha=alpha, zorder=1)


def add_scale_and_legend(fig, axes, levels, names: tuple[str, ...]) -> None:
    """Colorbar of the level sets, and one legend below the panels with the named entries found in any panel"""
    found = {}
    for ax in axes:
        found.update(zip(*reversed(ax.get_legend_handles_labels())))
    names = [n for n in names if n in found]
    fig.colorbar(levels, ax=axes, label="path length to the goal (m)", aspect=20, shrink=0.7)
    fig.set_figheight(fig.get_figheight() + 0.3)
    fig.legend([found[n] for n in names], names, loc="outside lower center", ncols=len(names))


def check_dynamics() -> None:
    """Full acceleration from V_MIN, and one full circle at OMEGA_MAX and V_MIN"""
    x0 = torch.tensor([0.0, 0.0, 0.0, V_MIN])

    n = 10
    X = rollout(x0, torch.tensor([A_MAX, 0.0]).repeat(1, n, 1), unicycle_step)[0]
    t_acc = (V_MAX - V_MIN) / A_MAX  # time to reach V_MAX
    expected = 0.5 * (V_MIN + V_MAX) * t_acc + V_MAX * (n * DT - t_acc)
    print(f"a = {A_MAX:g} m/s^2, {n} steps from v = {V_MIN:g}: distance {X[-1, 0]:.6f} m (expected {expected:.6f}), "
          f"final speed {X[-1, 3]:.6f} m/s (expected {V_MAX:.6f})")

    n = round(2 * math.pi / (OMEGA_MAX * DT))
    X = rollout(x0, torch.tensor([0.0, OMEGA_MAX]).repeat(1, n, 1), unicycle_step)[0]
    radius = V_MIN / OMEGA_MAX
    turned = n * OMEGA_MAX * DT
    exact = 2 * radius * abs(math.sin(turned / 2))  # continuous circle after the same angle
    print(f"omega = {OMEGA_MAX:g} rad/s, v = {V_MIN:g}, {n} steps ({turned:.4f} rad, a full circle is {2 * math.pi:.4f}): "
          f"{torch.linalg.norm(X[-1, :2]):.4f} m from the starting point (exact circle {exact:.4f}), "
          f"diameter {X[:, 1].max():.4f} m (exact {2 * radius:.4f})")


def check_walls(scenes: list[GapScene]) -> None:
    """Points on the wall's center line: in_collision must be true exactly outside the gaps, and the free runs as wide as the gaps"""
    s = np.linspace(0.0, WORLD, round(WORLD / WALL_CHECK_STEP) + 1)  # the wall runs across the whole world
    n_wrong, n_gaps, errors = 0, 0, []
    for scene in scenes:
        wall_xy = np.array(scene.gaps)[:, :2]
        centers, widths = wall_xy[:, 1 - scene.axis], np.array(scene.gaps)[:, 2]
        p = np.empty((len(s), 2))
        p[:, scene.axis], p[:, 1 - scene.axis] = wall_xy[0, scene.axis], s
        free = ~in_collision(torch.as_tensor(p, dtype=torch.float32), scene_to_torch(scene).obstacles).numpy()
        in_gap = np.abs(s[:, None] - centers) <= widths / 2  # [points, gaps]
        n_wrong += int((free != in_gap.any(axis=1)).sum())
        edges = np.flatnonzero(np.diff(np.r_[False, free, False].astype(int)))  # start and end index of every free run
        measured = (edges[1::2] - edges[::2]) * WALL_CHECK_STEP
        if len(measured) != len(widths):
            raise RuntimeError(f"seed {scene.seed}: {len(measured)} openings in the wall, {len(widths)} gaps")
        errors += list(np.abs(measured - widths[np.argsort(centers)]))
        n_gaps += len(widths)
    print(f"wall check, {len(scenes)} scenes, {len(s)} points each: {n_wrong} points differ from the gaps, "
          f"largest width error over {n_gaps} gaps {max(errors):.4f} m")


def report_scenes() -> None:
    """Gap, circle and width statistics of the test scenes, and results/e6_scenes.png with one alpha episode per scene"""
    from controllers import make_alpha  # imported here: only the figure needs the controllers
    from evaluate import outcome

    scenes = [make_gap_scene(s) for s in E6_TEST_SEEDS]
    counts = [len(sc.obstacles) for sc in scenes]
    widths = [w for sc in scenes for *_, w in sc.gaps]
    print(f"{len(scenes)} test scenes: {sum(len(sc.gaps) == 2 for sc in scenes)} with two gaps, "
          f"{min(counts)}-{max(counts)} obstacles, gap widths {min(widths):.3f}-{max(widths):.3f} m")

    check_walls(scenes)

    shown, titles, results = scenes[:FIGURE_SCENES], [], []
    for scene in shown:
        r = run_episode(make_alpha(N=FIGURE_N, seed=scene.seed), scene)
        results.append(r)
        titles.append(f"seed {scene.seed}, {outcome(r)}")
        print(f"seed {scene.seed}: alpha N = {FIGURE_N} {outcome(r)} after {r['steps']} steps")

    setup_style()
    fig, axes = scene_figure(shown, titles)
    top = max(float(sc.distance_map.values.max()) for sc in shown)  # one color scale for all panels
    for ax, scene, r in zip(axes, shown, results):
        levels = plot_levels(ax, scene, top)
        plot_heading(ax, scene)
        plot_trajectory(ax, r["trajectory"], label="MPPI trajectory")
        if r["collision"]:
            mark_collision(ax, r["trajectory"][-1])
    add_scale_and_legend(fig, axes, levels, ("start", "goal", "MPPI trajectory", "collision"))
    save_figure(fig, "e6_scenes")


def report_expert() -> None:
    """Alpha for every N in EXPERT_NS and the expert on the E6 tuning scenes with the map cost, and how close every timeout came"""
    from controllers import make_alpha, make_expert
    from evaluate import evaluate, summarize

    scenes = [make_gap_scene(s) for s in E6_TUNE_SEEDS]
    runs = [(f"alpha N = {n}", partial(make_alpha, N=n)) for n in EXPERT_NS] + [("expert", make_expert)]
    print(f"{len(scenes)} tuning scenes (seeds {E6_TUNE_SEEDS.start}-{E6_TUNE_SEEDS.stop - 1}), cost on the distance map")
    print(f"{'run':<14} {'success':>7} {'collision':>9} {'timeout':>7} {'mean cost':>9} {'ms/step':>7}")
    timeouts = []
    for name, make in runs:
        rows = evaluate(make, scenes, name, {})
        m = summarize(rows)
        n_out = {o: sum(row["outcome"] == o for row in rows) for o in ("success", "collision", "timeout")}
        print(f"{name:<14} {n_out['success']:7d} {n_out['collision']:9d} {n_out['timeout']:7d} "
              f"{m['mean_cost_success']:9.1f} {m['ms_per_step']:7.2f}")
        timeouts += [(name, make, scene) for scene, row in zip(scenes, rows) if row["outcome"] == "timeout"]
    print("mean cost over successes")

    print(f"smallest distance to the goal in every timeout ({GOAL_TOL} m is a success):")
    for name, make, scene in timeouts:
        X = run_episode(make(seed=scene.seed), scene)["trajectory"]  # the same episode again: evaluate keeps no trajectory
        d = np.linalg.norm(X[:, :2] - scene.goal, axis=1)
        print(f"  {name:<14} seed {scene.seed}: {d.min():.3f} m at step {d.argmin()}")
    if not timeouts:
        print("  no timeouts")


def report_chunks() -> None:
    """Policy chunks against Gaussian samples from the start of the two-gap test scenes: results/e6_gap_chunks.png and the gap they head for"""
    from flow_policy import UNICYCLE_CHECKPOINT, load_policy
    from mppi import MPPIConfig
    from obs import encode_obs

    policy, cfg = load_policy(UNICYCLE_CHECKPOINT), MPPIConfig()
    u_max = torch.tensor(UNICYCLE.u_max)

    def bundles(scene: GapScene) -> tuple[torch.Tensor, torch.Tensor]:
        """CHUNKS_N policy chunks and CHUNKS_N Gaussian samples around a zero plan, rolled out from the start, [N, H+1, 4]"""
        x0 = scene.initial_state()
        gen = torch.Generator().manual_seed(CHUNKS_SEED)
        chunks = policy.chunks(encode_obs(x0, scene), CHUNKS_N, gen)
        gaussian = (cfg.sigma * torch.randn(CHUNKS_N, cfg.H, 2, generator=gen)).clamp(-u_max, u_max)
        x0 = torch.as_tensor(x0, dtype=torch.float32)
        return rollout(x0, chunks, UNICYCLE.step), rollout(x0, gaussian, UNICYCLE.step)

    scenes = [sc for sc in map(make_gap_scene, E6_TEST_SEEDS) if len(sc.gaps) == 2]
    results = [bundles(sc) for sc in scenes]
    shares = []
    for scene, (X, _) in zip(scenes, results):
        gaps = torch.tensor(scene.gaps, dtype=torch.float32)[:, :2]
        nearest = torch.cdist(X[:, -1, :2], gaps).argmin(dim=1)  # gap nearest to the end of each rollout
        shares.append(float(torch.bincount(nearest, minlength=2).max()) / CHUNKS_N)
    print(f"{len(scenes)} test scenes with two gaps, {CHUNKS_N} policy chunks each from the start")
    print(f"share of the chunks that head for the more popular gap: mean {np.mean(shares):.1%}, "
          f"all {CHUNKS_N} agree in {sum(s == 1.0 for s in shares)} scenes")

    setup_style()
    shown = scenes[:2]
    fig, axes = scene_figure(shown, [f"seed {sc.seed}" for sc in shown])
    top = max(float(sc.distance_map.values.max()) for sc in shown)
    for ax, scene, (X, X_gauss) in zip(axes, shown, results):
        levels = plot_levels(ax, scene, top)
        for k in range(CHUNKS_N):
            plot_trajectory(ax, X_gauss[k], color=COLOR_SAMPLE, linewidth=0.7, alpha=0.7, zorder=3, label="Gaussian sample")
            plot_trajectory(ax, X[k], color=PALETTE[2], linewidth=0.7, alpha=0.7, zorder=3.5, label="policy chunk")
        plot_heading(ax, scene)
    add_scale_and_legend(fig, axes, levels, ("start", "goal", "policy chunk", "Gaussian sample"))
    save_figure(fig, "e6_gap_chunks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unicycle and gap scenes: dynamics, wall and scene checks")
    parser.add_argument("--expert", action="store_true", help="alpha and the expert on the E6 tuning scenes, saves nothing")
    parser.add_argument("--chunks", action="store_true", help="policy chunks and Gaussian samples on the test scenes with two gaps")
    args = parser.parse_args()
    if args.expert:
        report_expert()
    elif args.chunks:
        report_chunks()
    else:
        check_dynamics()
        report_scenes()
