"""Flow-matching policy that generates control sequences for MPPI sampling"""

import argparse
import copy
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

from cost import trajectory_cost
from env import (
    COLOR_REFERENCE,
    DATA_DIR,
    H,
    PALETTE,
    PANEL_SIZE,
    XLABEL,
    YLABEL,
    in_collision,
    make_scene,
    plot_scene,
    plot_trajectory,
    rollout,
    save_figure,
    scene_to_torch,
    setup_style,
)

HIDDEN = 256  # units per hidden layer
N_LAYERS = 3  # hidden layers
N_FREQ = 8  # sin/cos frequencies of the time features
EULER_STEPS = 10  # integration steps from noise to an action chunk

VAL_FRAC = 0.05  # fraction of episodes held out for validation
BATCH_SIZE = 256
LR = 1e-3  # initial learning rate, decayed to 0 with a cosine
VAL_SEED = 1  # noise seed of every validation pass
VAL_CHUNK = 4096  # rows per validation forward pass
PRINT_EVERY = 10  # epochs between training log lines
SMALL_EPOCHS = 20  # --small
EPOCHS = 200  # full training run
TAU_BINS = 10  # bins of the validation loss over tau
CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
FLOW_CHECKPOINT = CHECKPOINT_DIR / "flow.pt"
UNICYCLE_CHECKPOINT = CHECKPOINT_DIR / "flow_unicycle.pt"
DEMOS = DATA_DIR / "demos.npz"
UNICYCLE_DEMOS = DATA_DIR / "demos_unicycle.npz"
CHECK_PAIRS = 500  # --check-chunks: held-out pairs
CHECK_SEED = 0  # --check-chunks: pair choice and sampling noise
NEAR_BLOCKER = 2.0  # m, --check-chunks figure: states within this distance of the blocker's edge
FIG_SAMPLES = 20  # --check-chunks figure: sampled chunks per panel

TOY_MEANS = (-2.0, 2.0)  # x of the two toy modes, y = 0
TOY_STD = 0.3  # standard deviation of each toy mode
TOY_LR = 1e-3
TOY_BATCH = 512
TOY_STEPS = 3000  # flow-matching training steps
TOY_MSE_STEPS = 2000  # MSE baseline training steps
TOY_PRINT_EVERY = 500
TOY_SAMPLES = 1000
TOY_PATHS = 100  # paths drawn in panel (c)
TOY_GAP = 1.0  # |x| < TOY_GAP counts as between the modes
TOY_LIM = 3.5  # axis limit of the toy plots

Velocity = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]  # (obs, a, tau) -> [B, act_dim]
BatchLoss = Callable[[nn.Module, torch.Tensor, torch.Tensor, torch.Generator], torch.Tensor]  # -> [B]


@dataclass(frozen=True)
class TrainEnv:
    """Files of the policy of one robot"""

    demos: Path
    checkpoint: Path
    figure: str  # loss curves, results/<figure>.png


ENVS = {  # --env choices
    "double_integrator": TrainEnv(DEMOS, FLOW_CHECKPOINT, "fm_training"),
    "unicycle": TrainEnv(UNICYCLE_DEMOS, UNICYCLE_CHECKPOINT, "fm_training_unicycle"),
}


def mlp(in_dim: int, out_dim: int) -> nn.Sequential:
    """N_LAYERS hidden layers of HIDDEN units with SiLU, then a linear output layer"""
    layers: list[nn.Module] = []
    width = in_dim
    for _ in range(N_LAYERS):
        layers += [nn.Linear(width, HIDDEN), nn.SiLU()]
        width = HIDDEN
    layers.append(nn.Linear(width, out_dim))
    return nn.Sequential(*layers)


def time_features(tau: torch.Tensor) -> torch.Tensor:
    """[B] -> [B, 1 + 2 * N_FREQ]: tau, sin(k pi tau), cos(k pi tau) for k = 1..N_FREQ"""
    k = torch.arange(1, N_FREQ + 1, dtype=tau.dtype, device=tau.device)
    angle = math.pi * tau[:, None] * k  # [B, N_FREQ]
    return torch.cat([tau[:, None], torch.sin(angle), torch.cos(angle)], dim=1)


class VelocityNet(nn.Module):
    """Velocity field v(obs, a, tau) of the flow from noise (tau = 0) to action chunks (tau = 1)"""

    def __init__(self, obs_dim: int, act_dim: int) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.net = mlp(obs_dim + act_dim + 1 + 2 * N_FREQ, act_dim)

    def forward(self, obs: torch.Tensor, a: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, a, time_features(tau)], dim=1))


def flow_matching_loss(
    velocity: Velocity,
    obs: torch.Tensor,
    a1: torch.Tensor,
    gen: torch.Generator | None = None,
    tau: torch.Tensor | None = None,
) -> torch.Tensor:
    """Conditional flow-matching loss per row [B] for data chunks a1 [B, act_dim]; tau ~ U[0, 1] unless given"""
    # Lipman et al. 2023, eq. 23 with sigma_min = 0
    a0 = torch.randn(a1.shape, generator=gen, dtype=a1.dtype, device=a1.device)
    if tau is None:
        tau = torch.rand(a1.shape[0], generator=gen, dtype=a1.dtype, device=a1.device)
    a_tau = (1.0 - tau[:, None]) * a0 + tau[:, None] * a1
    return ((velocity(obs, a_tau, tau) - (a1 - a0)) ** 2).mean(dim=1)


@torch.no_grad()
def sample(
    velocity: Velocity,
    obs: torch.Tensor,
    act_dim: int,
    n_steps: int = EULER_STEPS,
    gen: torch.Generator | None = None,
    return_path: bool = False,
) -> torch.Tensor:
    """Integrate da/dtau = v(obs, a, tau) from a0 ~ N(0, I) with n_steps Euler steps; [B, act_dim] or the path [n_steps + 1, B, act_dim]"""
    # Euler integration of Lipman et al. 2023, eq. 1
    B = len(obs)
    a = torch.randn(B, act_dim, generator=gen, dtype=obs.dtype, device=obs.device)
    path = [a]
    for k in range(n_steps):
        tau = torch.full((B,), k / n_steps, dtype=obs.dtype, device=obs.device)
        a = a + velocity(obs, a, tau) / n_steps
        path.append(a)
    return torch.stack(path) if return_path else a


def check() -> None:
    """Shapes, the exact single-chunk field (zero error, zero loss) and the loss of an untrained net"""
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    obs_dim, act_dim = 18, 32

    net = VelocityNet(obs_dim, act_dim)
    n_params = sum(p.numel() for p in net.parameters())
    out = net(torch.randn(5, obs_dim, generator=gen), torch.randn(5, act_dim, generator=gen), torch.rand(5, generator=gen))
    print(f"VelocityNet({obs_dim}, {act_dim}): {n_params} parameters, output shape for a batch of 5: {tuple(out.shape)}")

    c = 2.0 * torch.rand(act_dim, generator=gen) - 1.0  # single data chunk in [-1, 1]

    def exact(obs: torch.Tensor, a: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        return (c - a) / (1.0 - tau[:, None])

    a = sample(exact, torch.zeros(100, 0), act_dim, gen=gen)
    print(f"exact single-chunk field, {EULER_STEPS} Euler steps, 100 samples: max |a - c| = {(a - c).abs().max():.2e}")
    loss = flow_matching_loss(exact, torch.zeros(256, 0), c.expand(256, act_dim), gen=gen)
    print(f"exact single-chunk field, 256 rows with a1 = c: mean loss = {loss.mean():.2e} (max {loss.max():.2e})")

    a1 = 2.0 * torch.rand(4096, act_dim, generator=gen) - 1.0
    with torch.no_grad():
        loss = flow_matching_loss(net, torch.randn(4096, obs_dim, generator=gen), a1, gen=gen)
    print(f"untrained VelocityNet, 4096 rows with a1 ~ U[-1, 1]: mean loss = {loss.mean():.3f} "
          f"(a zero field gives E|a1 - a0|^2 / act_dim = 1/3 + 1 = 1.333)")


def load_demos(path: Path) -> dict[str, Any]:
    """Demonstrations with obs z-scored [M, 18] and act divided by act_scale (scalar or [2]) and flattened row by row [M, 32]"""
    d = np.load(path)
    obs = (d["obs"] - d["obs_mean"]) / d["obs_std"]
    act = (d["act"] / d["act_scale"]).reshape(len(d["act"]), -1)  # [u0x, u0y, u1x, u1y, ...]
    return {
        "obs": torch.as_tensor(obs, dtype=torch.float32),
        "act": torch.as_tensor(act, dtype=torch.float32),
        "episode": torch.as_tensor(d["episode"], dtype=torch.int64),
        "scene_seed": torch.as_tensor(d["scene_seed"], dtype=torch.int64),
        "obs_mean": torch.as_tensor(d["obs_mean"]),
        "obs_std": torch.as_tensor(d["obs_std"]),
        "act_scale": torch.as_tensor(d["act_scale"], dtype=torch.float32),  # scalar or [2]
    }


def split_episodes(
    episode: torch.Tensor, val_frac: float = VAL_FRAC, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pair indices (train, val) and the held-out episode ids; every pair of a held-out episode goes to validation"""
    n_episodes = int(episode.max()) + 1
    perm = torch.randperm(n_episodes, generator=torch.Generator().manual_seed(seed))
    val_episodes = perm[: max(1, round(val_frac * n_episodes))].sort().values
    is_val = torch.isin(episode, val_episodes)
    return torch.nonzero(~is_val).squeeze(1), torch.nonzero(is_val).squeeze(1), val_episodes


@torch.no_grad()
def _val_loss(model: nn.Module, batch_loss: BatchLoss, obs: torch.Tensor, act: torch.Tensor) -> float:
    """Mean batch_loss over all validation rows, always with the same noise"""
    model.eval()
    gen = torch.Generator().manual_seed(VAL_SEED)
    total = sum(batch_loss(model, obs[i : i + VAL_CHUNK], act[i : i + VAL_CHUNK], gen).sum().item()
                for i in range(0, len(obs), VAL_CHUNK))
    return total / len(obs)


def train(
    model: nn.Module,
    batch_loss: BatchLoss,
    data: dict[str, Any],
    train_idx: torch.Tensor,
    val_idx: torch.Tensor,
    epochs: int,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
    seed: int = 0,
) -> tuple[dict[str, list[float]], int]:
    """Adam with cosine decay to 0; returns per-epoch mean train and val loss and the best epoch (1-based), whose weights are loaded back"""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)  # shuffling and training noise
    obs, act = data["obs"], data["act"]
    val_obs, val_act = obs[val_idx], act[val_idx]
    steps_per_epoch = math.ceil(len(train_idx) / batch_size)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=0.0)

    history: dict[str, list[float]] = {"train": [], "val": []}
    best_val, best_epoch, best_state = math.inf, 0, copy.deepcopy(model.state_dict())
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = train_idx[torch.randperm(len(train_idx), generator=gen)]
        total = 0.0
        for i in range(0, len(order), batch_size):
            b = order[i : i + batch_size]
            loss = batch_loss(model, obs[b], act[b], gen).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        history["train"].append(total / len(order))
        history["val"].append(_val_loss(model, batch_loss, val_obs, val_act))

        if history["val"][-1] < best_val:
            best_val, best_epoch, best_state = history["val"][-1], epoch, copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch % PRINT_EVERY == 0:
            print(f"epoch {epoch:4d}: train {history['train'][-1]:.4f}  val {history['val'][-1]:.4f}  "
                  f"{time.perf_counter() - t0:6.1f} s")

    model.load_state_dict(best_state)
    print(f"best epoch {best_epoch}: val {best_val:.4f}")
    return history, best_epoch


def run_small() -> None:
    """Train VelocityNet(18, 32) on data/demos_small.npz for SMALL_EPOCHS epochs and print the split and history"""
    data = load_demos(DATA_DIR / "demos_small.npz")
    train_idx, val_idx, val_episodes = split_episodes(data["episode"])
    n_episodes = len(data["scene_seed"])
    print(f"split: train {len(train_idx)} pairs / {n_episodes - len(val_episodes)} episodes, "
          f"val {len(val_idx)} pairs / {len(val_episodes)} episodes (ids {val_episodes.tolist()}, "
          f"scene seeds {data['scene_seed'][val_episodes].tolist()})")
    tr_obs = data["obs"][train_idx]
    print("normalized train obs mean: " + " ".join(f"{v:+.2f}" for v in tr_obs.mean(0).tolist()))
    print("normalized train obs std:  " + " ".join(f"{v:.2f}" for v in tr_obs.std(0).tolist()))
    print(f"largest |act| (normalized): {data['act'].abs().max():.3f}")

    torch.manual_seed(0)
    model = VelocityNet(data["obs"].shape[1], data["act"].shape[1])
    history, best_epoch = train(model, flow_matching_loss, data, train_idx, val_idx, epochs=SMALL_EPOCHS)
    print("epoch   train     val")
    for e, (tr, va) in enumerate(zip(history["train"], history["val"]), start=1):
        print(f"{e:5d}  {tr:.4f}  {va:.4f}{'  <- best' if e == best_epoch else ''}")


CHECKPOINT_KINDS = ("flow", "bc")


def save_checkpoint(
    path: Path,
    kind: str,
    model: nn.Module,
    data: dict[str, Any],
    history: dict[str, list[float]],
    best_epoch: int,
    val_episodes: torch.Tensor,
    settings: dict[str, Any],
) -> None:
    """Kind, weights, network config, normalization, H, held-out episodes, history and settings; tensors and plain values only"""
    if kind not in CHECKPOINT_KINDS:
        raise ValueError(f"kind must be one of {CHECKPOINT_KINDS}, got {kind!r}")
    config = {"obs_dim": data["obs"].shape[1], "act_dim": data["act"].shape[1], "hidden": HIDDEN, "n_layers": N_LAYERS}
    if kind == "flow":
        config["n_freq"] = N_FREQ
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "kind": kind,
            "state_dict": model.state_dict(),
            "config": config,
            "obs_mean": data["obs_mean"].clone(),
            "obs_std": data["obs_std"].clone(),
            "act_scale": data["act_scale"].clone(),
            "H": H,
            "val_episodes": val_episodes.clone(),
            "history": {k: [float(v) for v in vals] for k, vals in history.items()},
            "best_epoch": int(best_epoch),
            "settings": settings,
        },
        path,
    )
    print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB)")


def load_flow(path: Path = FLOW_CHECKPOINT) -> tuple[VelocityNet, dict[str, Any]]:
    """VelocityNet with the saved weights (eval mode) and the checkpoint dict"""
    ck = torch.load(path)  # weights_only=True by default
    kind = ck.get("kind", "flow")  # checkpoints saved before "kind" existed are flow checkpoints
    if kind != "flow":
        raise ValueError(f"{path}: a {kind!r} checkpoint, not a flow checkpoint")
    cfg = ck["config"]
    if (cfg["hidden"], cfg["n_layers"], cfg["n_freq"]) != (HIDDEN, N_LAYERS, N_FREQ):
        raise ValueError(f"{path}: network config {cfg} differs from HIDDEN, N_LAYERS, N_FREQ in flow_policy.py")
    model = VelocityNet(cfg["obs_dim"], cfg["act_dim"])
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck


class FlowPolicy:
    """Trained velocity field with its normalization; samples action chunks [n, H, 2] in m/s^2 from a raw observation"""

    def __init__(self, model: VelocityNet, ck: dict[str, Any]) -> None:
        self.model = model.eval()
        self.obs_mean = ck["obs_mean"].float()
        self.obs_std = ck["obs_std"].float()
        self.act_scale = torch.as_tensor(ck["act_scale"], dtype=torch.float32)  # scalar or [2]; a float in older checkpoints
        self.horizon = int(ck["H"])
        self.info = {k: v for k, v in ck.items() if k != "state_dict"}  # config, history, held-out episodes, settings

    @torch.no_grad()
    def chunks(self, obs, n: int = 1, gen: torch.Generator | None = None, n_steps: int = EULER_STEPS) -> torch.Tensor:
        """n chunks [n, H, 2] in m/s^2 for one raw observation [18] from n_steps Euler steps, clipped to the control limits"""
        o = (torch.as_tensor(obs, dtype=torch.float32) - self.obs_mean) / self.obs_std
        a = sample(self.model, o.expand(n, -1), self.model.act_dim, n_steps, gen)
        return a.clamp(-1.0, 1.0).reshape(n, self.horizon, 2) * self.act_scale


def load_policy(path: Path = FLOW_CHECKPOINT) -> FlowPolicy:
    """FlowPolicy from a checkpoint saved by save_checkpoint"""
    model, ck = load_flow(path)
    return FlowPolicy(model, ck)


@torch.no_grad()
def val_loss_by_tau(model: nn.Module, data: dict[str, Any], val_idx: torch.Tensor, n_bins: int = TAU_BINS) -> list[float]:
    """Mean flow-matching loss of all held-out pairs with tau drawn inside each of n_bins equal bins, fixed noise"""
    model.eval()
    obs, act = data["obs"][val_idx], data["act"][val_idx]
    gen = torch.Generator().manual_seed(VAL_SEED)
    out = []
    for b in range(n_bins):
        tau = (b + torch.rand(len(obs), generator=gen)) / n_bins  # uniform in [b/n, (b+1)/n)
        out.append(flow_matching_loss(model, obs, act, gen, tau=tau).mean().item())
    return out


def plot_training(history: dict[str, list[float]], best_epoch: int, by_tau: list[float], fig_name: str) -> None:
    """results/<fig_name>.png: (a) loss per epoch, (b) validation loss per tau bin"""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter

    setup_style()
    fig, (ax_l, ax_t) = plt.subplots(1, 2, figsize=(2 * PANEL_SIZE + 0.6, PANEL_SIZE * 0.9), layout="constrained")
    epochs = range(1, len(history["train"]) + 1)
    ax_l.plot(epochs, history["train"], color=PALETTE[0], linewidth=1.2, label="training")
    ax_l.plot(epochs, history["val"], color=PALETTE[2], linewidth=1.2, label="validation")
    ax_l.axvline(best_epoch, color=COLOR_REFERENCE, linestyle="--", linewidth=0.8)
    ax_l.plot(best_epoch, history["val"][best_epoch - 1], "o", color=PALETTE[2], markersize=5, markeredgecolor=COLOR_REFERENCE,
              label=f"best epoch {best_epoch}")
    ax_l.set_yscale("log")
    ax_l.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 4, 5, 6, 7, 8)))
    ax_l.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax_l.yaxis.set_minor_formatter(NullFormatter())
    ax_l.set_xlabel("epoch")
    ax_l.set_ylabel("flow-matching loss")
    ax_l.set_title("(a) loss per epoch")
    ax_l.legend(loc="upper right")

    n_bins = len(by_tau)
    centers = [(b + 0.5) / n_bins for b in range(n_bins)]
    ax_t.plot(centers, by_tau, "o-", color=PALETTE[2], markersize=4, linewidth=1.2)
    ax_t.set_xlim(0.0, 1.0)
    ax_t.set_ylim(bottom=0.0)
    ax_t.set_xlabel(r"$\tau$ (bin center)")
    ax_t.set_ylabel("validation loss")
    ax_t.set_title(r"(b) validation loss per $\tau$ bin")
    save_figure(fig, fig_name)


def run_full(env: TrainEnv) -> None:
    """Train VelocityNet on all demonstrations of env for EPOCHS epochs, save its checkpoint and loss curves"""
    data = load_demos(env.demos)
    train_idx, val_idx, val_episodes = split_episodes(data["episode"])
    print(f"split: train {len(train_idx)} pairs / {len(data['scene_seed']) - len(val_episodes)} episodes, "
          f"val {len(val_idx)} pairs / {len(val_episodes)} episodes")

    torch.manual_seed(0)
    model = VelocityNet(data["obs"].shape[1], data["act"].shape[1])
    t0 = time.perf_counter()
    history, best_epoch = train(model, flow_matching_loss, data, train_idx, val_idx, epochs=EPOCHS)
    seconds = time.perf_counter() - t0
    print(f"trained {EPOCHS} epochs in {seconds / 60:.1f} min")

    settings = {"data": env.demos.name, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR, "seed": 0,
                "val_frac": VAL_FRAC, "val_seed": VAL_SEED, "train_seconds": round(seconds, 1)}
    save_checkpoint(env.checkpoint, "flow", model, data, history, best_epoch, val_episodes, settings)
    ck = torch.load(env.checkpoint)
    print(f"reloaded with torch.load (weights_only=True): keys {sorted(ck)}")

    by_tau = val_loss_by_tau(model, data, val_idx)
    print("validation loss per tau bin: " + " ".join(f"{v:.3f}" for v in by_tau))
    plot_training(history, best_epoch, by_tau, env.figure)


def run_plot_only(env: TrainEnv) -> None:
    """Redraw the loss curves of env from its checkpoint and the held-out episodes of its demonstrations"""
    model, ck = load_flow(env.checkpoint)
    data = load_demos(DATA_DIR / ck["settings"]["data"])
    val_idx = torch.nonzero(torch.isin(data["episode"], ck["val_episodes"])).squeeze(1)
    by_tau = val_loss_by_tau(model, data, val_idx)
    print(f"best epoch {ck['best_epoch']}: val {ck['history']['val'][ck['best_epoch'] - 1]:.4f}")
    print("validation loss per tau bin: " + " ".join(f"{v:.3f}" for v in by_tau))
    plot_training(ck["history"], ck["best_epoch"], by_tau, env.figure)


def check_chunks(policy: Any, fig_name: str, label: str = "sampled chunk") -> None:
    """Offline check on held-out pairs: one chunk of policy.chunks against the expert's, by cost and collisions; saves results/<fig_name>.png"""
    d = np.load(DEMOS)
    held_out = np.nonzero(np.isin(d["episode"], policy.info["val_episodes"].numpy()))[0]
    rng = np.random.default_rng(CHECK_SEED)
    pairs = rng.choice(held_out, size=min(CHECK_PAIRS, len(held_out)), replace=False)
    gen = torch.Generator().manual_seed(CHECK_SEED)
    scenes: dict[int, Any] = {}

    def scene_of(i: int):
        seed = int(d["scene_seed"][d["episode"][i]])
        if seed not in scenes:
            scenes[seed] = make_scene(seed)
        return scenes[seed]

    cost, hit, first_gap = [], [], []
    for i in pairs:
        st = scene_to_torch(scene_of(i))
        U = torch.stack([policy.chunks(d["obs"][i], 1, gen)[0], torch.as_tensor(d["act"][i])])  # [policy, expert]
        X = rollout(torch.as_tensor(d["state"][i]), U)
        cost.append(trajectory_cost(X, U, st.goal, st.obstacles).numpy())
        hit.append(in_collision(X[:, 1:, :2], st.obstacles).any(dim=1).numpy())
        first_gap.append(torch.linalg.norm(U[0, 0] - U[1, 0]).item())
    cost, hit = np.array(cost), np.array(hit)
    ratio = cost[:, 0] / cost[:, 1]
    print(f"{len(pairs)} held-out pairs from {len(scenes)} scenes, one sampled chunk each")
    print(f"cost ratio policy / expert: median {np.median(ratio):.3f}, 90th percentile {np.percentile(ratio, 90):.3f}, "
          f"policy cheaper in {np.mean(ratio < 1):.1%}")
    print(f"collision within 16 steps: policy {hit[:, 0].mean():.1%}, expert {hit[:, 1].mean():.1%}")
    print(f"mean ||first sampled action - expert first action||: {np.mean(first_gap):.3f} m/s^2")

    near = [i for i in held_out
            if np.linalg.norm(d["state"][i, :2] - scene_of(i).obstacles[0, :2]) - scene_of(i).obstacles[0, 2] < NEAR_BLOCKER]
    shown = np.random.default_rng(CHECK_SEED).choice(near, size=4, replace=False)

    import matplotlib.pyplot as plt

    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(2 * PANEL_SIZE, 2 * PANEL_SIZE + 0.4), layout="constrained")
    for ax, i in zip(axes.ravel(), shown):
        scene = scene_of(i)
        x0 = torch.as_tensor(d["state"][i])
        plot_scene(ax, scene)
        X = rollout(x0, policy.chunks(d["obs"][i], FIG_SAMPLES, gen))
        for k in range(FIG_SAMPLES):
            plot_trajectory(ax, X[k], color=PALETTE[0], linewidth=0.7, alpha=0.7, label=label)
        plot_trajectory(ax, rollout(x0, torch.as_tensor(d["act"][i])[None])[0], color=PALETTE[2], linewidth=2.2,
                        zorder=5, label="expert chunk")
        ax.set_title(f"scene {scene.seed}, step {d['step'][i]}")
    for ax in axes[1]:
        ax.set_xlabel(XLABEL)
    for ax in axes[:, 0]:
        ax.set_ylabel(YLABEL)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    keep = {lab: h for h, lab in zip(handles, labels) if lab in (label, "expert chunk")}
    axes[0, 0].legend(keep.values(), keep.keys(), loc="upper left")
    save_figure(fig, fig_name)


def toy_batch(n: int, gen: torch.Generator | None = None) -> torch.Tensor:
    """[n, 2] samples of two equally likely Gaussians at (TOY_MEANS[i], 0) with standard deviation TOY_STD"""
    side = torch.randint(0, 2, (n,), generator=gen)
    mean = torch.tensor(TOY_MEANS)[side]
    pts = TOY_STD * torch.randn(n, 2, generator=gen)
    pts[:, 0] += mean
    return pts


def toy_exact_velocity(obs: torch.Tensor, a: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """Exact marginal velocity E[a1 - a0 | a_tau = a] of the toy data, the minimizer of the flow-matching loss"""
    t = tau[:, None]
    var = (1.0 - t) ** 2 + (t * TOY_STD) ** 2  # Var(a_tau | mode), per axis
    gain = (t * TOY_STD**2 - (1.0 - t)) / var  # Cov(a1 - a0, a_tau | mode) / var
    means = torch.tensor([[m, 0.0] for m in TOY_MEANS], dtype=a.dtype)  # [2 modes, 2]
    diff = a[:, None, :] - t[:, None] * means  # [B, modes, 2]
    log_w = -(diff**2).sum(dim=2) / (2.0 * var)  # mode posterior up to a constant, equal priors
    w = torch.softmax(log_w, dim=1)  # [B, modes]
    cond = means + gain[:, None] * diff  # E[a1 - a0 | a_tau, mode]
    return (w[:, :, None] * cond).sum(dim=1)


def run_toy() -> None:
    """Flow matching against MSE on a two-mode 2D distribution; prints mode fractions and saves results/fm_toy.png"""
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    empty = torch.zeros(TOY_BATCH, 0)

    net = VelocityNet(0, 2)
    opt = torch.optim.Adam(net.parameters(), lr=TOY_LR)
    t0 = time.perf_counter()
    for step in range(1, TOY_STEPS + 1):
        loss = flow_matching_loss(net, empty, toy_batch(TOY_BATCH, gen), gen).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % TOY_PRINT_EVERY == 0:
            print(f"flow matching step {step:4d}: loss {loss.item():.3f}")
    print(f"trained in {time.perf_counter() - t0:.1f} s")

    eval_rows = 200_000
    with torch.no_grad():
        a1 = toy_batch(eval_rows, gen)
        floor = flow_matching_loss(toy_exact_velocity, torch.zeros(eval_rows, 0), a1, gen).mean().item()
        trained = flow_matching_loss(net, torch.zeros(eval_rows, 0), a1, gen).mean().item()
    print(f"loss on {eval_rows} fresh rows: trained net {trained:.3f}, exact marginal field (the minimum) {floor:.3f}")

    mse = mlp(1, 2)
    opt = torch.optim.Adam(mse.parameters(), lr=TOY_LR)
    zeros = torch.zeros(TOY_BATCH, 1)
    for _ in range(TOY_MSE_STEPS):
        loss = ((mse(zeros) - toy_batch(TOY_BATCH, gen)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        mse_out = mse(torch.zeros(1, 1))[0]
    print(f"MSE baseline: output ({mse_out[0]:.3f}, {mse_out[1]:.3f}), final loss {loss.item():.3f} "
          f"(the data variance per axis is {(TOY_MEANS[1] ** 2 + 2 * TOY_STD ** 2) / 2:.3f})")

    path = sample(net, torch.zeros(TOY_SAMPLES, 0), 2, gen=torch.Generator().manual_seed(0), return_path=True)
    end = path[-1]
    left = end[:, 0] < 0
    print(f"flow samples: {left.float().mean():.1%} left of x = 0, {(end[:, 0].abs() < TOY_GAP).float().mean():.1%} in the gap |x| < {TOY_GAP}")

    import matplotlib.pyplot as plt

    setup_style()
    data = toy_batch(TOY_SAMPLES, gen)
    fig, (ax_d, ax_s, ax_p) = plt.subplots(1, 3, figsize=(3 * PANEL_SIZE, PANEL_SIZE * 0.9), layout="constrained")
    mse_marker = {"marker": "X", "markersize": 11, "color": COLOR_REFERENCE, "markeredgecolor": "white", "linestyle": "none", "zorder": 5}
    ax_d.scatter(data[:, 0], data[:, 1], s=3, color=PALETTE[1], alpha=0.5, linewidths=0)
    ax_d.plot(*mse_out.tolist(), label="MSE output", **mse_marker)
    ax_d.set_title("(a) data and MSE output")
    colors = [PALETTE[0] if l else PALETTE[2] for l in left.tolist()]
    ax_s.scatter(end[:, 0], end[:, 1], s=3, c=colors, alpha=0.5, linewidths=0)
    ax_s.plot(*mse_out.tolist(), label="MSE output", **mse_marker)
    ax_s.set_title(f"(b) flow samples, {left.float().mean():.0%} left")
    for ax in (ax_d, ax_s):
        ax.set_xlim(-TOY_LIM, TOY_LIM)
        ax.set_ylim(-TOY_LIM, TOY_LIM)
        ax.set_aspect("equal")
        ax.set_xlabel("$a_1$")
        ax.set_ylabel("$a_2$")
    ax_d.legend(loc="upper left")

    taus = torch.linspace(0.0, 1.0, path.shape[0])
    for i in range(TOY_PATHS):
        ax_p.plot(taus, path[:, i, 0], color=colors[i], linewidth=0.7, alpha=0.7)
    ax_p.set_xlim(0.0, 1.0)
    ax_p.set_ylim(-TOY_LIM, TOY_LIM)
    ax_p.set_xlabel(r"$\tau$")
    ax_p.set_ylabel("$a_1$ along the path")
    ax_p.set_title(f"(c) {TOY_PATHS} sample paths")
    save_figure(fig, "fm_toy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Flow-matching policy")
    parser.add_argument("--env", choices=list(ENVS), default="double_integrator", help="robot whose demonstrations are used")
    parser.add_argument("--check", action="store_true", help="shape, sampler and loss checks")
    parser.add_argument("--toy", action="store_true", help="two-mode 2D toy: flow matching against MSE")
    parser.add_argument("--small", action="store_true", help=f"train {SMALL_EPOCHS} epochs on data/demos_small.npz, save nothing")
    parser.add_argument("--plot-only", action="store_true", help="redraw the loss curves from the checkpoint")
    parser.add_argument("--check-chunks", action="store_true", help="sampled chunks against the expert's on held-out pairs")
    args = parser.parse_args()
    if args.env != "double_integrator" and (args.check or args.toy or args.small or args.check_chunks):
        parser.error("--env unicycle applies to the training and --plot-only")

    if args.check:
        check()
    elif args.toy:
        run_toy()
    elif args.small:
        run_small()
    elif args.plot_only:
        run_plot_only(ENVS[args.env])
    elif args.check_chunks:
        check_chunks(load_policy(), "fm_chunks")
    else:
        run_full(ENVS[args.env])
