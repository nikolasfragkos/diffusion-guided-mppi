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

### `python mppi.py`

Gaussian MPPI (Williams et al. 2018) with the locked settings: N = 256 samples, horizon H = 16, temperature lambda = 1, noise standard deviation sigma = 1 m/s^2, one update per control step, warm start by shifting the plan. Samples are clamped to the control limits and the plan is updated with the noise that was actually applied, so the plan always stays feasible. The expert used for demonstrations is the same controller with N = 2048 and 3 updates per step.

- Prints the cost range and the effective sample size (ESS) of a single planning update on scene 0, then one line per scene for closed-loop runs on seeds 0-4 (outcome, steps, mean ESS, milliseconds per control step).
- Saves:
  - `results/mppi_one_step.png`: one planning update from the start of scene 0; sampled trajectories colored by their relative weight on a log scale, and the new plan dashed.
  - `results/mppi_5_scenes.png`: closed-loop MPPI trajectories on seeds 0-4.
  - `results/mppi_episode.gif`: the closed-loop episode on scene 0 in real time (10 frames per second), with 64 of the sampled trajectories, the 5 highest-weight samples, the executed plan, the path so far, and step, ESS and best sample cost per frame.

### `python mppi.py --sweep`

Tunes the MPPI parameters on 20 fixed tuning scenes (seeds 1000-1019), one parameter at a time: lambda in {0.1, 1, 10, 100}, then sigma in {0.5, 1, 2} at the chosen lambda (checked both at N = 256 and at expert size), then N in {64, 256, 1024}. The selection rule is: highest success rate first; if success is equal and the mean cost of successful episodes is within 1%, prefer the smoother controls (lower mean ||u_t - u_{t-1}||^2); otherwise prefer the lower cost. When the rule disagrees between N = 256 and expert size, the expert-size choice wins. N stays 256 for the main controller.

Options:

- `--seeds 0 1 2`: repeat every configuration for several MPPI seeds and report mean, standard deviation and range over seeds (default: seed 0 only).
- `--lambda 1.0`: fix lambda instead of tuning it, and run only the sigma and N stages.

Saves:

- `results/mppi_sweep.csv` (or `results/mppi_sweep_lam<lambda>.csv` with `--lambda`): one row per stage, configuration and MPPI seed, with success, collision and timeout rates, mean cost and steps of successful episodes, smoothness, mean ESS, ESS / N and milliseconds per control step.
- `results/mppi_sweep.png`: success rate and mean ESS against lambda (only when lambda is tuned).

### `python mppi.py --lambda-seeds`

Runs lambda in {0.1, 1, 10} with sigma = 1 and N = 256 on the tuning scenes for MPPI seeds 0, 1 and 2, prints mean, standard deviation and range over seeds per lambda, and saves `results/mppi_lambda_seeds.csv`.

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
