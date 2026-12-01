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

## Scene seeds

A scene is fully determined by its seed, and every seed range has one purpose. The ranges are defined once in `env.py` (`FIGURE_SEEDS`, `TUNE_SEEDS`, `TEST_SEEDS`, `TRAIN_SEEDS`), and importing `env` raises an error if any two of them overlap.

- 0-4: figures and GIFs.
- 1000-1019: tuning of lambda and sigma.
- 10000-10199: the test set (200 scenes). Results are reported on it, and no parameter is ever tuned on it.
- 20000-20999: training demonstrations (1000 expert episodes).

When a controller is evaluated, every episode gets a fresh controller whose random seed equals the scene seed. Each episode is therefore independent of the others and can be replayed exactly on its own.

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

The step cost is w_g ||p - g||^2 + w_u ||u||^2 + 1000 per colliding step, with w_g = 1 and w_u = 0.1. Inside the cost, a point counts as colliding when it lies within 0.15 m (the safety margin) of an obstacle, or outside the world. The real collision check that decides success or failure uses no margin: only a point inside an obstacle or outside the world collides. The trajectory cost pairs each input u_t with the state x_{t+1} it produces and sums over the horizon.

- Prints the cost and the number of colliding steps (with the margin and without) of three hand-made input sequences on scene 0: zero input (942.79, 0 colliding steps), full acceleration towards the goal (743.90, 0) and full acceleration into the left wall (7195.10, 6).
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

### `python controllers.py`

The shared controller interface and factories. `controllers.py` defines the `Controller` protocol (`reset(scene)`, `act(state) -> u`), `make_alpha(N=256, seed=0)` (Gaussian MPPI with the locked settings, only N and the seed changed), `make_expert(seed=0)` (N = 2048, 3 updates per step) and the `CONTROLLERS` dictionary that scripts use to pick a controller by name (`alpha`, `expert`).

- Runs alpha (N = 256, seed 0) on scene 0 twice, each time with a fresh controller, then the expert once. Prints outcome, steps, mean ESS and milliseconds per control step for each run, and whether the two alpha trajectories are identical (they are: same scene, same seed).
- Saves nothing.

### `python evaluate.py`

Evaluates one controller on the test scenes. Each episode uses a fresh controller seeded with the scene seed.

Options:

- `--controller {alpha, expert}`: the controller (default `alpha`).
- `--N 256`: samples per update, alpha only (default 256).
- `--seeds {test, tune}`: the 200 test scenes or the 20 tuning scenes (default `test`).
- `--n-scenes 200`: evaluate on the first n scenes of the set (default all).
- `--replay SEED`: rerun the single episode on scene SEED exactly as in the evaluation, print it step by step and save it as a GIF, instead of evaluating.

The run is named `alpha_N<N>` or `expert`, with the suffix `_tune` on the tuning scenes (e.g. `expert_tune`), so a tuning run never replaces a test-set result.

- Prints a summary: success, collision and timeout rates; a 95% Wilson interval for the success rate; mean cost and mean steps of successful episodes with their standard errors; mean ESS; milliseconds per control step (total time over total steps); and the wall-clock time. For the expert it also prints the data-collection estimate: 1000 training episodes x mean steps x milliseconds per step, in minutes, and the expected number of (observation, chunk) pairs.
- The episode cost is the shared step cost summed over the executed path, pairing each input u_t with the state x_{t+1} it produces. Cost and steps are averaged over successful episodes only, so compare success rates first: a controller that fails on hard scenes is averaged over easier ones.
- Saves:
  - `results/eval/<run>.csv`: one row per episode with controller, parameters (e.g. `N`), scene seed, outcome, steps, episode cost, mean ESS (empty for controllers without ESS) and milliseconds per control step.
  - `results/eval_summary.csv`: one row per run with the summary above. Rerunning a run replaces its own row; the rows of other runs are kept.

With `--replay SEED`:

- Prints one line per step: speed, distance to the nearest obstacle edge (negative inside), distance to the nearest wall, the control and the ESS of the plan made at that state.
- Saves:
  - `results/replay/<run>_<SEED>.gif`: the episode in real time, drawn like `results/mppi_episode.gif`.
  - `results/replay/<run>_<SEED>_last10.png`: the last 9 control steps and the outcome frame side by side.

The expert collides in test scenes 10032 and 10097 because it approaches the wall faster than it can brake within its 1.6 s horizon; failed expert episodes are dropped from the demonstrations.

### `python experiments/e1_samples.py`

Experiment E1: how success, cost and time per control step depend on the number of samples N. Runs alpha with N in {8, 16, 32, 64, 128, 256, 1024} on all 200 test scenes, through the same code as `evaluate.py` (about 2 minutes on the reference machine).

- Prints a table per N: success, collision and timeout rates, mean cost and steps of successful episodes with standard errors, mean ESS, ESS / N and milliseconds per control step.
- Saves:
  - `results/eval/alpha_N<N>.csv` and the matching rows of `results/eval_summary.csv`, as `evaluate.py` does.
  - `results/e1_alpha.csv`: the seven summaries, one row per N.
  - `results/e1_samples.png` and `results/e1_samples.pdf`: (a) success rate with 95% Wilson intervals, (b) mean cost of successful episodes with standard errors, (c) milliseconds per control step on a log axis, all against N on a log2 axis. If `results/eval_summary.csv` has an `expert` row, the expert is drawn as a dashed horizontal line in all three panels.

Options:

- `--plot-only`: skip the runs and redraw the table and the figure from `results/e1_alpha.csv` and `results/eval_summary.csv`.

Run `python evaluate.py --controller expert` first so that the figure includes the expert line.

### Files in `results/`

Every file in `results/` and the command that makes it:

| File | Command |
|---|---|
| `scenes.png`, `scenes.pdf`, `pd_baseline.png` | `python env.py` |
| `random_rollouts.png` | `python cost.py` |
| `mppi_one_step.png`, `mppi_5_scenes.png`, `mppi_episode.gif` | `python mppi.py` |
| `mppi_sweep.csv`, `mppi_sweep.png` | `python mppi.py --sweep --seeds 0 1 2` |
| `mppi_sweep_lam1.csv` | `python mppi.py --sweep --lambda 1.0 --seeds 0 1 2` |
| `mppi_lambda_seeds.csv` | `python mppi.py --lambda-seeds` |
| `eval/alpha_N256_tune.csv` and its row in `eval_summary.csv` | `python evaluate.py --seeds tune` |
| `eval/expert_tune.csv` and its row in `eval_summary.csv` | `python evaluate.py --controller expert --seeds tune` |
| `eval/alpha_N<N>.csv` for N in {8, 16, 32, 64, 128, 256, 1024}, their rows in `eval_summary.csv`, `e1_alpha.csv`, `e1_samples.png`, `e1_samples.pdf` | `python experiments/e1_samples.py` |
| `eval/expert.csv` and its row in `eval_summary.csv` | `python evaluate.py --controller expert` |
| `e1_samples.png`, `e1_samples.pdf` with the expert line | `python experiments/e1_samples.py --plot-only` (after the expert run) |
| `replay/expert_10032.gif`, `replay/expert_10032_last10.png` | `python evaluate.py --controller expert --replay 10032` |
| `replay/expert_10097.gif`, `replay/expert_10097_last10.png` | `python evaluate.py --controller expert --replay 10097` |
| `replay/alpha_N256_10032.gif`, `replay/alpha_N256_10032_last10.png` | `python evaluate.py --replay 10032` |
| `replay/alpha_N256_10097.gif`, `replay/alpha_N256_10097_last10.png` | `python evaluate.py --replay 10097` |

## References

- G. Williams, P. Drews, B. Goldfain, J. M. Rehg, E. A. Theodorou, "Information Theoretic Model Predictive Control: Theory and Applications to Autonomous Driving", IEEE Transactions on Robotics, 2018.
- G. Williams, A. Aldrich, E. A. Theodorou, "Model Predictive Path Integral Control: From Theory to Parallel Computation", Journal of Guidance, Control, and Dynamics, 2017.
- Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, M. Le, "Flow Matching for Generative Modeling", ICLR 2023.
- C. Chi, S. Feng, Y. Du, Z. Xu, E. Cousineau, B. Burchfiel, S. Song, "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion", RSS 2023.
- E. B. Wilson, "Probable Inference, the Law of Succession, and Statistical Inference", Journal of the American Statistical Association, 1927.
- S. Ross, G. Gordon, D. Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning", AISTATS 2011.
- R. Kusumoto, L. Palmieri, M. Spies, A. Csiszar, K. O. Arras, "Informed Information Theoretic Model Predictive Control", ICRA 2019.
- V.-A. Le, R. Tumu, R. Mangharam, "Toward Single-Step MPPI via Differentiable Predictive Control", arXiv:2604.01539, 2026.
- H. Xue, C. Pan, Z. Yi, G. Qu, G. Shi, "Full-Order Sampling-Based MPC for Torque-Level Locomotion Control via Diffusion-Style Annealing", arXiv:2409.15610, 2024.
- C. Pan, Z. Yi, G. Shi, G. Qu, "Model-Based Diffusion for Trajectory Optimization", NeurIPS 2024.
- Y. Li, M. Chen, "Unifying Model Predictive Path Integral Control, Reinforcement Learning, and Diffusion Models for Optimal Control and Planning", arXiv:2502.20476, 2025.
