# Diffusion-Guided MPPI

Sampling-based model predictive control (MPPI) for a 2D double integrator that has to reach a goal among circular obstacles. Standard MPPI draws its control perturbations from a Gaussian around the previous plan. This project replaces that proposal with samples from a flow-matching policy trained on demonstrations from a high-budget MPPI expert. The aim is for a small sample budget to match the expert's quality.

The project compares:

- **MPPI**: Gaussian sampling, warm-started by shifting the previous plan.
- **Expert MPPI**: the same controller with many more samples and several iterations per step. It generates the demonstrations.
- **Behavior cloning (MSE)**: a network that regresses the expert's control sequence directly.
- **Flow-matching policy**: a generative policy whose samples are used directly or as the MPPI proposal.

All controllers share one environment, one step cost and one interface (`reset(scene)`, `act(state) -> u`), so the comparison is fair.

## Installation

Python 3.10 is required. PyTorch is installed as the CPU build. A GPU is used automatically when one is available.

### Ubuntu

```bash
/usr/bin/python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows

```bat
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## How to run

Activate the virtual environment first (`source .venv/bin/activate` on Ubuntu, `.venv\Scripts\activate` on Windows), then run each script from the repository root. The commands are the same on both systems. Figures are written to `results/`, which is created if missing.

### `python env.py`

Environment, dynamics and the obstacle-blind PD baseline.

- Prints a dynamics check: a constant input u = (1, 0) for 10 steps from rest must give p_x = 0.5 m and v_x = 1 m/s (exact zero-order-hold discretization, so the error is float32 rounding only).
- Prints the outcome of the PD baseline (`success`, `collision` or `timeout`) for seeds 0-4. The PD controller drives straight at the goal, so it collides with the obstacle that every scene places on the start-goal line.
- Saves:
  - `results/scenes.png` and `results/scenes.pdf`: the scenes of seeds 0-4 (start, goal, obstacles, straight start-goal line).
  - `results/pd_baseline.png`: the same scenes with the PD trajectory and its collision point.

### `python cost.py`

Shared trajectory cost and a timing benchmark.

- Prints the cost and the number of colliding steps of three hand-made input sequences on scene 0: zero input, full acceleration towards the goal, and full acceleration into the left wall.
- Times one batched rollout plus cost for N = 256, 1000 and 2048 random input sequences (mean and standard deviation over 50 calls) and estimates the time per control step of the expert MPPI (2048 samples x 3 iterations).
- Saves:
  - `results/random_rollouts.png`: 50 random rollouts from the start of scene 0, colored by trajectory cost (dark = cheap).

## References

- G. Williams, P. Drews, B. Goldfain, J. M. Rehg, E. A. Theodorou, "Information Theoretic Model Predictive Control: Theory and Applications to Autonomous Driving", IEEE Transactions on Robotics, 2018.
- G. Williams, A. Aldrich, E. A. Theodorou, "Model Predictive Path Integral Control: From Theory to Parallel Computation", Journal of Guidance, Control, and Dynamics, 2017.
- Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, M. Le, "Flow Matching for Generative Modeling", ICLR 2023.
- C. Chi, S. Feng, Y. Du, Z. Xu, E. Cousineau, B. Burchfiel, S. Song, "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion", RSS 2023.
- S. Ross, G. Gordon, D. Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning", AISTATS 2011.
- R. Kusumoto, L. Palmieri, M. Spies, A. Csiszar, K. O. Arras, "Informed Information Theoretic Model Predictive Control", ICRA 2019.
- V.-A. Le, R. Tumu, R. Mangharam, "Toward Single-Step MPPI via Differentiable Predictive Control", arXiv:2604.01539, 2026.
- H. Xue, C. Pan, Z. Yi, G. Qu, G. Shi, "Full-Order Sampling-Based MPC for Torque-Level Locomotion Control via Diffusion-Style Annealing", arXiv:2409.15610, 2024.
- C. Pan, Z. Yi, G. Shi, G. Qu, "Model-Based Diffusion for Trajectory Optimization", NeurIPS 2024.
- Y. Li, M. Chen, "Unifying Model Predictive Path Integral Control, Reinforcement Learning, and Diffusion Models for Optimal Control and Planning", arXiv:2502.20476, 2025.
