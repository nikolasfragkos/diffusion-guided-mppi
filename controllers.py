"""Controllers sharing the reset(scene) and act(state) -> u interface"""

from dataclasses import replace
from typing import Any, Callable, Protocol

import numpy as np

from env import FIGURE_SEEDS, Scene, make_scene, run_episode
from mppi import EXPERT_CONFIG, MPPI, MPPIConfig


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


CONTROLLERS: dict[str, Callable[..., Controller]] = {"alpha": make_alpha, "expert": make_expert}


def _summary(name: str, r: dict[str, Any]) -> str:
    outcome = "success" if r["success"] else "collision" if r["collision"] else "timeout"
    return f"{name:<8} {outcome:<9} steps {r['steps']:3d}  mean ESS {r['mean_ess']:7.1f}  {r['ms_per_step']:5.1f} ms/step"


if __name__ == "__main__":
    scene = make_scene(FIGURE_SEEDS[0])

    runs = [run_episode(CONTROLLERS["alpha"](N=256, seed=0), scene) for _ in range(2)]
    for i, r in enumerate(runs):
        print(_summary(f"alpha #{i + 1}", r))
    same = np.array_equal(runs[0]["trajectory"], runs[1]["trajectory"])
    print(f"identical trajectories: {same}")

    print(_summary("expert", run_episode(CONTROLLERS["expert"](seed=0), scene)))
