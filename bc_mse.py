"""Behavior-cloning baseline trained with a mean-squared-error loss"""

import argparse
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn

from env import COLOR_REFERENCE, PALETTE, PANEL_SIZE, save_figure, setup_style
from flow_policy import (
    BATCH_SIZE,
    CHECKPOINT_DIR,
    DEMOS,
    EPOCHS,
    HIDDEN,
    LR,
    N_LAYERS,
    VAL_FRAC,
    VAL_SEED,
    check_chunks,
    load_demos,
    mlp,
    save_checkpoint,
    split_episodes,
    train,
)

BC_CHECKPOINT = CHECKPOINT_DIR / "bc_mse.pt"


def mse_loss(model: nn.Module, obs: torch.Tensor, act: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """Squared error between model(obs) and act averaged over the act_dim numbers -> [B]; gen is unused"""
    return ((model(obs) - act) ** 2).mean(dim=1)


def load_bc(path: Path = BC_CHECKPOINT) -> tuple[nn.Sequential, dict[str, Any]]:
    """mlp(obs_dim, act_dim) with the saved weights (eval mode) and the checkpoint dict"""
    ck = torch.load(path)  # weights_only=True by default
    if ck.get("kind") != "bc":
        raise ValueError(f"{path}: a {ck.get('kind', 'flow')!r} checkpoint, not a bc checkpoint")
    cfg = ck["config"]
    if (cfg["hidden"], cfg["n_layers"]) != (HIDDEN, N_LAYERS):
        raise ValueError(f"{path}: network config {cfg} differs from HIDDEN, N_LAYERS in flow_policy.py")
    model = mlp(cfg["obs_dim"], cfg["act_dim"])
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck


class BCPolicy:
    """Deterministic MSE regressor with its normalization; same chunks() interface as FlowPolicy"""

    def __init__(self, model: nn.Sequential, ck: dict[str, Any]) -> None:
        self.model = model.eval()
        self.obs_mean = ck["obs_mean"].float()
        self.obs_std = ck["obs_std"].float()
        self.act_scale = torch.as_tensor(ck["act_scale"], dtype=torch.float32)  # as in FlowPolicy
        self.horizon = int(ck["H"])
        self.info = {k: v for k, v in ck.items() if k != "state_dict"}

    @torch.no_grad()
    def chunks(self, obs, n: int = 1, gen: torch.Generator | None = None) -> torch.Tensor:
        """The single predicted chunk repeated n times [n, H, 2] in m/s^2, clipped to the control limits; gen is unused"""
        o = (torch.as_tensor(obs, dtype=torch.float32) - self.obs_mean) / self.obs_std
        a = self.model(o[None])  # [1, act_dim]
        return (a.clamp(-1.0, 1.0).reshape(1, self.horizon, 2) * self.act_scale).repeat(n, 1, 1)


def load_bc_policy(path: Path = BC_CHECKPOINT) -> BCPolicy:
    """BCPolicy from a checkpoint saved by save_checkpoint with kind 'bc'"""
    model, ck = load_bc(path)
    return BCPolicy(model, ck)


def plot_training(history: dict[str, list[float]], best_epoch: int) -> None:
    """results/bc_training.png: training and validation MSE per epoch, best epoch marked"""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter

    setup_style()
    fig, ax = plt.subplots(figsize=(PANEL_SIZE + 0.6, PANEL_SIZE * 0.9), layout="constrained")
    epochs = range(1, len(history["train"]) + 1)
    ax.plot(epochs, history["train"], color=PALETTE[0], linewidth=1.2, label="training")
    ax.plot(epochs, history["val"], color=PALETTE[2], linewidth=1.2, label="validation")
    ax.axvline(best_epoch, color=COLOR_REFERENCE, linestyle="--", linewidth=0.8)
    ax.plot(best_epoch, history["val"][best_epoch - 1], "o", color=PALETTE[2], markersize=5, markeredgecolor=COLOR_REFERENCE,
            label=f"best epoch {best_epoch}")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 4, 5, 6, 7, 8)))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE (normalized actions)")
    ax.set_title("BC regressor, MSE per epoch")
    ax.legend(loc="center right")
    save_figure(fig, "bc_training")


def run_full() -> None:
    """Train mlp(18, 32) with the MSE loss on the flow policy's split and settings; save checkpoints/bc_mse.pt and results/bc_training.png"""
    data = load_demos(DEMOS)
    train_idx, val_idx, val_episodes = split_episodes(data["episode"])
    print(f"split: train {len(train_idx)} pairs / {len(data['scene_seed']) - len(val_episodes)} episodes, "
          f"val {len(val_idx)} pairs / {len(val_episodes)} episodes")

    torch.manual_seed(0)
    model = mlp(data["obs"].shape[1], data["act"].shape[1])
    print(f"mlp({data['obs'].shape[1]}, {data['act'].shape[1]}): {sum(p.numel() for p in model.parameters())} parameters")
    t0 = time.perf_counter()
    history, best_epoch = train(model, mse_loss, data, train_idx, val_idx, epochs=EPOCHS)
    seconds = time.perf_counter() - t0
    print(f"trained {EPOCHS} epochs in {seconds / 60:.1f} min; best epoch {best_epoch}: "
          f"train {history['train'][best_epoch - 1]:.4f}, val {history['val'][best_epoch - 1]:.4f} "
          f"(final train {history['train'][-1]:.4f}, val {history['val'][-1]:.4f})")

    settings = {"data": DEMOS.name, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR, "seed": 0,
                "val_frac": VAL_FRAC, "val_seed": VAL_SEED, "train_seconds": round(seconds, 1)}
    save_checkpoint(BC_CHECKPOINT, "bc", model, data, history, best_epoch, val_episodes, settings)
    plot_training(history, best_epoch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Behavior-cloning baseline (MSE)")
    parser.add_argument("--check-chunks", action="store_true", help="predicted chunks against the expert's on held-out pairs")
    args = parser.parse_args()

    if args.check_chunks:
        check_chunks(load_bc_policy(), "bc_chunks", label="predicted chunk")
    else:
        run_full()
