"""Experiment E3: mode averaging of alpha and gamma against the MPPI temperature on the symmetric scene"""

import argparse
import csv
import math
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for env, evaluate and controllers

from collect_data import passing_side
from controllers import Controller, get_policy, make_alpha, make_gamma, make_gamma_refine
from e1_samples import ALPHA_LABEL, GAMMA_LABEL
from env import (
    COLOR_REFERENCE,
    COLOR_SAMPLE,
    E3_SEEDS,
    PALETTE,
    PANEL_SIZE,
    RESULTS_DIR,
    XLABEL,
    YLABEL,
    Scene,
    plot_scene,
    plot_trajectory,
    rollout,
    run_episode,
    save_figure,
    setup_style,
    symmetric_scene,
)
from evaluate import _fmt, collision_hit, episode_cost, outcome, summarize, wilson
from flow_policy import FLOW_CHECKPOINT
from obs import encode_obs

E3_N = 64  # samples per update of alpha and gamma
E3_LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0)  # MPPI temperatures
E3_OFFSETS = tuple(float(o) for o in np.round(np.linspace(-0.3, 0.3, 21), 3))  # m, blocker shift in y
E3_PER_OFFSET = 10  # episodes per offset, controller seeds from E3_SEEDS
E3_REFINE = (1, 2)  # refinement iterations of the refine runs, each at lambda = 1
ONE_STEP_SEEDS = range(20)  # --one-step: controller seeds
SPLIT = 0.2  # a step counts as split if min(W_L, 1 - W_L) > SPLIT
E3_DIR = RESULTS_DIR / "e3"  # per-episode CSVs, <controller>_lam<lam>.csv
E3_CSV = RESULTS_DIR / "e3_modes.csv"
CONTROLLERS = {"alpha": make_alpha, "gamma": make_gamma}  # called with N = E3_N, lam and seed
CHOICES = (*CONTROLLERS, "refine")  # --controllers; refine runs make_gamma_refine for each n_refine in E3_REFINE
INT_COLUMNS = ("N", "scene_seed", "steps", "side", "blends", "first_blend", "deepest_blend_step")
POLICY_CHUNKS = 200  # plot_lambda: flow chunks from the start of each offset scene
POLICY_CHUNK_SEED = 0  # their generator
REFINE_LABEL = "pick and refine (1, 2 iterations)"
REFINE_SHIFT = (1.25, 1.6)  # plot_lambda: refine1 and refine2 drawn at lambda = 1 times these factors
AVG_LAMBDAS = (10.0, 0.01)  # plot_averaging: the recorded episode's lambda, then the near-argmin one
AVG_XLIM, AVG_YLIM = (0.0, 7.0), (2.0, 8.0)  # m, plot_averaging panels (a) and (b)
SAMPLE_WIDTH = (0.3, 2.0)  # pt, sample line width at w / max(w) = 0 and 1
SAMPLE_ALPHA = (0.12, 0.9)  # sample opacity at w / max(w) = 0 and 1
FLOAT_COLUMNS = ("lam", "offset", "cost", "mean_ess", "w_policy", "ms_per_step", "max_split", "max_blend_depth")


def sides(X: torch.Tensor, scene: Scene) -> torch.Tensor:
    """+1 / -1 per rollout of X [N, H+1, 4]: left / right of obstacle 0 (seen from the start), as collect_data.passing_side"""
    c = torch.as_tensor(scene.obstacles[0, :2], dtype=X.dtype)
    d = torch.as_tensor(scene.goal - scene.start, dtype=X.dtype)
    P = X[..., :2]  # [N, H+1, 2]
    k = torch.linalg.vector_norm(P - c, dim=-1).argmin(dim=1)  # closest step per rollout
    q = P[torch.arange(len(X)), k] - c  # [N, 2]
    cross = d[0] * q[:, 1] - d[1] * q[:, 0]  # (goal - start) x (p - c)
    return torch.where(cross > 0, 1, -1)


def one_step() -> None:
    """One gamma update from the start of symmetric_scene(0.0) per lambda and controller seed"""
    scene = symmetric_scene(0.0)
    x0 = torch.tensor([*scene.start, 0.0, 0.0], dtype=torch.float32)  # at rest
    y_mid = float(scene.start[1])  # mirror axis y = 5
    n_seeds = len(ONE_STEP_SEEDS)
    print(f"symmetric scene, start state, one update of gamma (N = {E3_N}), controller seeds 0-{n_seeds - 1}")
    print(f"{'lambda':>8} {'W_L':>7} {'split':>7} {'ESS':>7} {'w_policy':>9} {'|y_end - 5|':>12} {'std y_end policy':>17}")
    for lam in E3_LAMBDAS:
        w_left, ess, w_policy, y_off, y_std = [], [], [], [], []
        for seed in ONE_STEP_SEEDS:
            c = make_gamma(N=E3_N, seed=seed, lam=lam)
            c.reset(scene)
            U = c.plan(x0)
            dbg = c.debug
            w_left.append(float(dbg["w"][sides(dbg["X"], scene) == 1].sum()))
            ess.append(float(dbg["ess"]))
            w_policy.append(float(dbg["w_policy"]))
            y_off.append(abs(float(rollout(x0, U[None])[0, -1, 1]) - y_mid))
            y_std.append(float(dbg["X"][: c.n_policy, -1, 1].std()))
        w_left = np.array(w_left)
        n_split = int((np.minimum(w_left, 1.0 - w_left) > SPLIT).sum())
        print(
            f"{lam:>8g} {w_left.mean():7.3f} {n_split:>4d}/{n_seeds:<2d} {np.mean(ess):7.2f} {np.mean(w_policy):9.3f}"
            f" {np.mean(y_off):12.3f} {np.mean(y_std):17.3f}"
        )


def e3_scenes() -> list[tuple[float, Scene]]:
    """E3_PER_OFFSET copies of symmetric_scene(offset) per offset; the k-th scene gets seed E3_SEEDS[k]"""
    offsets = [o for o in E3_OFFSETS for _ in range(E3_PER_OFFSET)]
    if len(offsets) != len(E3_SEEDS):
        raise ValueError(f"{len(offsets)} E3 scenes but {len(E3_SEEDS)} E3_SEEDS")
    return [(o, replace(symmetric_scene(o), seed=s)) for o, s in zip(offsets, E3_SEEDS)]


class SplitRecorder:
    """Wraps an MPPI controller; before the blocker's centre x, records how its weights split and whether its plan blends"""

    def __init__(self, inner: Controller, scene: Scene) -> None:
        self.inner = inner
        self.scene = scene
        self._clear()

    def _clear(self) -> None:
        self.n_acts = 0
        self.max_split = 0.0
        self.blends = 0
        self.first_blend: int | None = None
        self.max_blend_depth = 0.0
        self.deepest_blend_step: int | None = None

    @property
    def debug(self) -> dict:
        return getattr(self.inner, "debug", {})

    def reset(self, scene: Scene) -> None:
        self.inner.reset(scene)
        self.scene = scene
        self._clear()

    def act(self, state: np.ndarray) -> np.ndarray:
        u = self.inner.act(state)
        t, self.n_acts = self.n_acts, self.n_acts + 1
        cx, cy, r = (float(v) for v in self.scene.obstacles[0])
        if state[0] >= cx:
            return u
        d = self.inner.debug
        X, w, S = d["X"].cpu(), d["w"].cpu(), d["S"].cpu()
        w_left = float(w[sides(X, self.scene) > 0].sum())
        self.max_split = max(self.max_split, min(w_left, 1.0 - w_left))

        x = torch.as_tensor(state, dtype=torch.float32)
        X_plan = rollout(x, d["plan"].cpu()[None])[0]  # [H+1, 4]
        c = torch.tensor([cx, cy])
        depth = r - float(torch.linalg.vector_norm(X_plan[1:, :2] - c, dim=-1).min())  # > 0: plan inside obstacle 0
        best_in = float(torch.linalg.vector_norm(X[int(S.argmin()), 1:, :2] - c, dim=-1).min()) < r
        if depth > 0.0 and not best_in:
            self.blends += 1
            self.first_blend = t if self.first_blend is None else self.first_blend
            if depth > self.max_blend_depth:
                self.max_blend_depth, self.deepest_blend_step = depth, t
        return u


def run_name(name: str, lam: float) -> str:
    return f"{name}_lam{lam:g}"


def run_e3(name: str, make: Callable[..., Controller], lam: float) -> list[dict[str, Any]]:
    """One episode per E3 scene with a fresh controller seeded by the scene seed; writes E3_DIR/<run>.csv"""
    rows = []
    for offset, scene in e3_scenes():
        controller = make(seed=scene.seed)
        rec = SplitRecorder(controller, scene)
        r = run_episode(rec, scene)
        rows.append(
            {
                "controller": name,
                "N": E3_N,
                "lam": lam,
                "offset": offset,
                "scene_seed": scene.seed,
                "outcome": outcome(r),
                "hit": collision_hit(r, scene),
                "steps": r["steps"],
                "cost": episode_cost(r, scene),
                "mean_ess": r["mean_ess"],
                "w_policy": getattr(controller, "mean_w_policy", None),  # gamma only, else empty
                "ms_per_step": r["ms_per_step"],  # includes the recorder's work
                "side": passing_side(r["trajectory"], scene),
                "max_split": rec.max_split,
                "blends": rec.blends,
                "first_blend": rec.first_blend,
                "max_blend_depth": rec.max_blend_depth,
                "deepest_blend_step": rec.deepest_blend_step,
            }
        )
    E3_DIR.mkdir(parents=True, exist_ok=True)
    path = E3_DIR / f"{run_name(name, lam)}.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: _fmt(v) for k, v in r.items()} for r in rows)
    print(f"saved {path}")
    return rows


def load_e3(path: Path) -> list[dict[str, Any]]:
    """Per-episode rows of one E3 CSV with numbers parsed; empty cells become None"""
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in INT_COLUMNS:
            r[k] = int(r[k]) if r.get(k) else None
        for k in FLOAT_COLUMNS:
            r[k] = float(r[k]) if r.get(k) else None
    return rows


def report() -> None:
    """One row per run in E3_DIR: summary, collision Wilson CI, left share, split episodes, blends, w_policy; writes E3_CSV"""
    runs = [load_e3(p) for p in sorted(E3_DIR.glob("*.csv"))]
    runs = sorted((rows for rows in runs if rows), key=lambda rows: (rows[0]["controller"], rows[0]["lam"]))
    if not runs:
        print(f"no CSV files in {E3_DIR}")
        return
    table = []
    print(
        f"\n{'controller':<10} {'lambda':>7} {'success':>7} {'coll':>6} {'coll 95% CI':>13} {'tout':>6} {'cost':>17} "
        f"{'steps':>6} {'ESS':>6} {'left':>6} {'split':>6} {'blends':>6} {'w_policy':>8}"
    )
    for rows in runs:
        name, lam, n = rows[0]["controller"], rows[0]["lam"], len(rows)
        s = summarize(rows)
        lo, hi = wilson(sum(r["outcome"] == "collision" for r in rows), n)
        w = [r["w_policy"] for r in rows if r["w_policy"] is not None]
        row = {
            "run": run_name(name, lam),
            "controller": name,
            "N": rows[0]["N"],
            "lam": lam,
            **s,
            "collision_ci_low": lo,
            "collision_ci_high": hi,
            "left_share": sum(r["side"] > 0 for r in rows) / n,
            "split_episodes": sum(r["max_split"] > SPLIT for r in rows),
            "blends": sum(r["blends"] for r in rows),
            "mean_w_policy": sum(w) / len(w) if w else math.nan,
        }
        table.append(row)
        w_text = "-" if not w else f"{row['mean_w_policy']:.3f}"
        print(
            f"{name:<10} {lam:>7g} {s['success_rate']:7.1%} {s['collision_rate']:6.1%} {lo:6.1%}-{hi:6.1%} "
            f"{s['timeout_rate']:6.1%} {s['mean_cost_success']:8.1f} +- {s['se_cost_success']:5.1f} "
            f"{s['mean_steps_success']:6.1f} {s['mean_ess']:6.1f} {row['left_share']:6.1%} "
            f"{row['split_episodes']:>6d} {row['blends']:>6d} {w_text:>8}"
        )
    with E3_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows({k: _fmt(v) for k, v in r.items()} for r in table)
    print(f"\nsaved {E3_CSV}")


def load_table(path: Path = E3_CSV) -> list[dict[str, Any]]:
    """Rows of e3_modes.csv, numbers parsed (empty cells and nan become nan)"""
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    text = ("run", "controller")
    return [{k: v if k in text else (float(v) if v else math.nan) for k, v in r.items()} for r in rows]


def policy_left_share() -> float:
    """Share of POLICY_CHUNKS flow chunks from the start passing left of the blocker, averaged over E3_OFFSETS"""
    policy = get_policy(FLOW_CHECKPOINT)
    shares = []
    for offset in E3_OFFSETS:
        scene = symmetric_scene(offset)
        x0 = torch.tensor([*scene.start, 0.0, 0.0], dtype=torch.float32)  # at rest
        gen = torch.Generator().manual_seed(POLICY_CHUNK_SEED)
        X = rollout(x0, policy.chunks(encode_obs(x0.numpy(), scene), POLICY_CHUNKS, gen))
        shares.append(float((sides(X, scene) > 0).float().mean()))
    return float(np.mean(shares))


def plot_lambda(path: Path = E3_CSV) -> None:
    """(a) collision and timeout rate, (b) share passing left, (c) cost of successes, against lambda"""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FormatStrFormatter, NullLocator

    if not path.exists():
        print(f"{path} not found, e3_lambda skipped")
        return
    rows = load_table(path)
    policy_left = policy_left_share()
    print(f"policy's own left share from the start ({POLICY_CHUNKS} chunks per offset, mean over offsets): {policy_left:.3f}")

    setup_style()
    fig, (ax_c, ax_l, ax_j) = plt.subplots(1, 3, figsize=(3 * PANEL_SIZE, PANEL_SIZE * 0.9), layout="constrained")
    lines = {"alpha": (ALPHA_LABEL, PALETTE[0]), "gamma": (GAMMA_LABEL, PALETTE[2])}
    for name, (label, color) in lines.items():
        rs = sorted((r for r in rows if r["controller"] == name), key=lambda r: r["lam"])
        if not rs:
            continue
        lam = [r["lam"] for r in rs]
        coll = np.array([r["collision_rate"] for r in rs])
        err = [coll - [r["collision_ci_low"] for r in rs], [r["collision_ci_high"] for r in rs] - coll]
        style = {"color": color, "marker": "o", "markersize": 4}
        ax_c.errorbar(lam, coll, yerr=err, capsize=2.5, label=label, **style)
        ax_c.plot(lam, [r["timeout_rate"] for r in rs], linestyle="--", **style)
        ax_l.plot(lam, [r["left_share"] for r in rs], **style)
        ax_j.errorbar(lam, [r["mean_cost_success"] for r in rs], yerr=[r["se_cost_success"] for r in rs], capsize=2.5, **style)

    refine = [r for n in E3_REFINE for r in rows if r["controller"] == f"refine{n}"]
    if refine:
        x = [r["lam"] * f for r, f in zip(refine, REFINE_SHIFT)]
        style = {"color": PALETTE[2], "marker": "o", "markersize": 5, "markerfacecolor": "white", "linestyle": "none"}
        coll = np.array([r["collision_rate"] for r in refine])
        err = [coll - [r["collision_ci_low"] for r in refine], [r["collision_ci_high"] for r in refine] - coll]
        ax_c.errorbar(x, coll, yerr=err, capsize=2.5, label=REFINE_LABEL, **style)
        ax_c.plot(x, [r["timeout_rate"] for r in refine], **style)
        ax_l.plot(x, [r["left_share"] for r in refine], **style)
        ax_j.errorbar(x, [r["mean_cost_success"] for r in refine], yerr=[r["se_cost_success"] for r in refine], capsize=2.5, **style)

    ax_c.set_ylim(0, 1)
    ax_c.set_ylabel("share of episodes")
    ax_c.set_title(f"(a) collisions (solid, 95% Wilson CI)\nand timeouts (dashed), $N$ = {E3_N}")
    ax_l.axhline(0.5, color=COLOR_REFERENCE, linestyle=":", linewidth=1.0, zorder=1)
    ax_l.axhline(policy_left, color=COLOR_REFERENCE, linestyle="--", linewidth=1.0, zorder=1, label="policy chunks from the start")
    ax_l.set_ylim(0, 1)
    ax_l.set_ylabel("share passing left of the blocker")
    ax_l.set_title("(b) side of the blocker")
    ax_j.set_yscale("log")
    ax_j.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax_j.yaxis.set_minor_formatter(FormatStrFormatter("%g"))
    ax_j.set_ylabel("cost of successes")
    ax_j.set_title(r"(c) mean cost of successes $\pm$ SE")
    for ax in (ax_c, ax_l, ax_j):
        ax.set_xscale("log")
        ax.set_xticks(E3_LAMBDAS, [f"{lam:g}" for lam in E3_LAMBDAS])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(r"temperature $\lambda$")

    handles, labels = ax_c.get_legend_handles_labels()
    handles += [
        Line2D([], [], color=COLOR_REFERENCE, linewidth=1.0, linestyle="--"),
        Line2D([], [], color=COLOR_REFERENCE, linewidth=1.0, linestyle=":"),
    ]
    labels += [f"(b) policy chunks from the start ({policy_left:.0%} left)", "(b) even split"]
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    save_figure(fig, "e3_lambda", (".png", ".pdf"))


class _Snapshot:
    """Passes act calls through; before act call number step, keeps the state, the generator state and the warm-start plan"""

    def __init__(self, inner, step: int) -> None:
        self.inner, self.step, self.n_acts = inner, step, 0
        self.saved: dict[str, Any] | None = None

    @property
    def debug(self) -> dict:
        return self.inner.debug

    def reset(self, scene: Scene) -> None:
        self.inner.reset(scene)
        self.n_acts = 0

    def act(self, state: np.ndarray) -> np.ndarray:
        if self.n_acts == self.step:
            self.saved = {"x": torch.as_tensor(state, dtype=torch.float32), "gen": self.inner.gen.get_state(), "U": self.inner.U.clone()}
        u = self.inner.act(state)
        if self.n_acts == self.step:
            self.saved["plan"] = self.inner.debug["plan"].clone()
        self.n_acts += 1
        return u


def plot_averaging() -> None:
    """Gamma's deepest blend at lambda = 10: the same 64 samples weighted with lambda = 10 and 0.01, and the episode"""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    path = E3_DIR / f"{run_name('gamma', AVG_LAMBDAS[0])}.csv"
    if not path.exists():
        print(f"{path} not found, e3_averaging skipped")
        return
    row = max(load_e3(path), key=lambda r: r["max_blend_depth"])
    if row.get("deepest_blend_step") is None:
        print(f"no blend step in {path} (no blend, or a CSV without deepest_blend_step), e3_averaging skipped")
        return
    seed, t = row["scene_seed"], row["deepest_blend_step"]
    scene = next(sc for _, sc in e3_scenes() if sc.seed == seed)

    snap = _Snapshot(make_gamma(N=E3_N, seed=seed, lam=AVG_LAMBDAS[0]), t)
    r = run_episode(snap, scene)
    saved = snap.saved
    x = saved["x"]
    c = torch.as_tensor(scene.obstacles[0, :2], dtype=torch.float32)
    rad = float(scene.obstacles[0, 2])
    print(f"gamma lambda = {AVG_LAMBDAS[0]:g}, scene seed {seed} (offset {row['offset']:+.2f} m), {outcome(r)} after "
          f"{r['steps']} steps; deepest blend at step {t}, x = ({x[0]:.2f}, {x[1]:.2f}), max depth {row['max_blend_depth']:.3f} m")

    updates = []
    for lam in AVG_LAMBDAS:
        ctrl = make_gamma(N=E3_N, seed=seed, lam=lam)
        ctrl.reset(scene)
        ctrl.gen.set_state(saved["gen"])
        ctrl.U = saved["U"].clone()
        U = ctrl.plan(x)
        d = ctrl.debug
        X_plan = rollout(x, U[None])[0]
        w = d["w"]
        w_left = float(w[sides(d["X"], scene) > 0].sum())
        depth = rad - float(torch.linalg.vector_norm(X_plan[1:, :2] - c, dim=-1).min())
        updates.append({"lam": lam, "K": ctrl.n_policy, "X": d["X"], "w": w, "w_left": w_left, "ess": float(d["ess"]), "X_plan": X_plan, "U": U})
        print(f"  lambda = {lam:g}: W_L {w_left:.3f}, W_R {1 - w_left:.3f}, ESS {float(d['ess']):.1f}, "
              f"plan depth into the blocker {depth:+.3f} m (> 0: inside)")
    same = torch.equal(updates[0]["X"], updates[1]["X"])
    print(f"  same samples for both lambdas: {same}; lambda = {AVG_LAMBDAS[0]:g} reproduces the episode's plan: "
          f"{torch.allclose(updates[0]['U'], saved['plan'])}")

    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(3 * PANEL_SIZE, PANEL_SIZE + 0.9), layout="constrained")
    for k, (ax, u) in enumerate(zip(axes[:2], updates)):
        plot_scene(ax, scene)
        side = sides(u["X"], scene)
        rel = (u["w"] / u["w"].max()).numpy()
        for i in np.argsort(rel):  # heaviest drawn last
            policy = i < u["K"]  # policy chunks come first
            color = (PALETTE[0] if side[i] > 0 else PALETTE[2]) if policy else COLOR_SAMPLE
            plot_trajectory(
                ax, u["X"][i], color=color, zorder=3,
                linewidth=SAMPLE_WIDTH[0] + (SAMPLE_WIDTH[1] - SAMPLE_WIDTH[0]) * rel[i],
                alpha=SAMPLE_ALPHA[0] + (SAMPLE_ALPHA[1] - SAMPLE_ALPHA[0]) * rel[i],
            )
        plot_trajectory(ax, u["X_plan"], color=COLOR_REFERENCE, linewidth=2.2, linestyle="--", zorder=5)
        ax.set_xlim(*AVG_XLIM)
        ax.set_ylim(*AVG_YLIM)
        ax.set_xlabel(XLABEL)
        ax.set_title(
            f"({'ab'[k]}) $\\lambda$ = {u['lam']:g}: $W_L$ = {u['w_left']:.2f}, $W_R$ = {1 - u['w_left']:.2f}\n"
            f"ESS = {u['ess']:.1f} of {E3_N}"
        )
    axes[0].set_ylabel(YLABEL)

    ax = axes[2]
    plot_scene(ax, scene)
    plot_trajectory(ax, r["trajectory"], color=PALETTE[3])
    ax.plot(*r["trajectory"][t, :2], "o", markersize=7, markerfacecolor="white", markeredgecolor=COLOR_REFERENCE, zorder=6)
    ax.set_xlabel(XLABEL)
    ax.set_title(f"(c) closed loop, $\\lambda$ = {AVG_LAMBDAS[0]:g}: {outcome(r)}\nin {r['steps']} steps, offset {row['offset']:+.2f} m")

    handles = [
        Line2D([], [], color=PALETTE[0], linewidth=1.5, label="policy chunk, left"),
        Line2D([], [], color=PALETTE[2], linewidth=1.5, label="policy chunk, right"),
        Line2D([], [], color=COLOR_SAMPLE, linewidth=1.5, label="Gaussian sample"),
        Line2D([], [], color=COLOR_REFERENCE, linewidth=2.2, linestyle="--", label="new plan, rolled out"),
        Line2D([], [], color=PALETTE[3], linewidth=1.5, label="(c) path of the episode"),
        Line2D([], [], marker="o", markersize=7, markerfacecolor="white", markeredgecolor=COLOR_REFERENCE,
               linestyle="none", label=f"(c) robot at step {t}"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3)
    save_figure(fig, "e3_averaging", (".png", ".pdf"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E3: mode averaging against the MPPI temperature")
    parser.add_argument("--one-step", action="store_true", help="one gamma update from the symmetric start per lambda")
    parser.add_argument("--controllers", nargs="+", choices=CHOICES, default=list(CHOICES))
    parser.add_argument("--lambdas", nargs="+", type=float, default=list(E3_LAMBDAS))
    parser.add_argument("--plot-only", action="store_true", help="run nothing, report from the CSV files")
    args = parser.parse_args()
    if args.one_step:
        one_step()
        raise SystemExit
    if not args.plot_only:
        for name in (c for c in args.controllers if c in CONTROLLERS):
            for lam in args.lambdas:
                print(f"running {run_name(name, lam)} on {len(E3_SEEDS)} near-symmetric scenes")
                run_e3(name, partial(CONTROLLERS[name], N=E3_N, lam=lam), lam)
        if "refine" in args.controllers:
            for n_refine in E3_REFINE:  # lambda = 1 only, --lambdas does not apply
                print(f"running {run_name(f'refine{n_refine}', 1.0)} on {len(E3_SEEDS)} near-symmetric scenes")
                run_e3(f"refine{n_refine}", partial(make_gamma_refine, N=E3_N, n_refine=n_refine, lam=1.0), 1.0)
    report()
    plot_lambda()
    plot_averaging()
