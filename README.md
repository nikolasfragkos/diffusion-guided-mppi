# Diffusion-Guided MPPI

Sampling-based model predictive control (MPPI) for a 2D double integrator that has to reach a goal among circular obstacles. Standard MPPI draws its control perturbations from a Gaussian around the previous plan. This project replaces that proposal with samples from a flow-matching policy trained on demonstrations from a high-budget MPPI expert. The aim is for a small sample budget to match the expert's quality.

The project compares:

- **MPPI**: Gaussian sampling, warm-started by shifting the previous plan.
- **Expert MPPI**: the same controller with many more samples and several iterations per step. It generates the demonstrations.
- **Behavior cloning (MSE)**: a network that regresses the expert's control sequence directly.
- **Flow-matching policy**: a generative policy whose samples are used directly or as the MPPI proposal.
- **Guided MPPI**: MPPI that draws half of its samples from the flow policy and half from the Gaussian around the previous plan.

All controllers share one environment, one step cost and one interface (`reset(scene)`, `act(state) -> u`), so the comparison is fair.

## Results at a glance

- Two modes (`results/modes_symmetric.png`): on the mirror-symmetric scene, 46 of 50 flow chunks from the start pass above the blocker and 4 below, while the BC regressor averages the two modes, points straight ahead and collides with the blocker after 19 steps.
- E1 (`results/e1_samples.png`): guided MPPI is cheaper than Gaussian MPPI at every sample count on the 200 test scenes (paired difference -78 +- 7 at N = 256) and matches the 2048 x 3 expert from N = 256 on.
- E2 (`results/e2_ood.png`): under three distribution shifts, guided MPPI (N = 64) keeps 96.5-100% success while the policy alone falls to 1.5-5.5%.
- E3 (`results/e3_lambda.png`, `results/e3_averaging.png`): no collision in 2520 episodes on near-symmetric scenes at any temperature lambda; weighted averaging does push guided MPPI's plan into the blocker (up to 0.41 m), but only a few steps after the start, and the next updates replan away from it.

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

## Reproducing every result

Every command of the table in [Files in `results/`](#files-in-results), in dependency order: each command comes after everything it reads (`data/demos.npz`, the checkpoints, earlier CSV files). Run them from the repository root with the virtual environment active. The commands are the same on Ubuntu and Windows. The lines starting with `#` are comments: bash and PowerShell ignore them; in the Windows command prompt (cmd) skip them.

```bash
# No data needed
python env.py
python cost.py
python mppi.py
python mppi.py --sweep --seeds 0 1 2
python mppi.py --sweep --lambda 1.0 --seeds 0 1 2
python mppi.py --lambda-seeds
python obs.py
python collect_data.py --symmetric
python collect_data.py --check
python flow_policy.py --toy
python evaluate.py --seeds tune
python evaluate.py --controller expert --seeds tune
# Demonstrations
python collect_data.py
python collect_data.py --inspect
# Policies
python flow_policy.py
python flow_policy.py --check-chunks
python bc_mse.py
python bc_mse.py --check-chunks
python controllers.py --modes
# Test set and E1
python experiments/e1_samples.py
python evaluate.py --controller expert
python experiments/e1_samples.py --plot-only
python evaluate.py --controller beta
python evaluate.py --controller bc
python experiments/e1_samples.py --controllers gamma
python evaluate.py --controller gamma --N 256
python experiments/e1_samples.py --split
python evaluate.py --controller expert --replay 10032
python evaluate.py --controller expert --replay 10097
python evaluate.py --replay 10032
python evaluate.py --replay 10097
python evaluate.py --controller beta --replay 10002
python evaluate.py --controller bc --replay 10002
python evaluate.py --controller expert --replay 10002
python evaluate.py --controller beta --replay 10000
python evaluate.py --controller bc --replay 10000
python evaluate.py --controller expert --replay 10000
python evaluate.py --controller gamma --N 256 --replay 10002
python evaluate.py --controller gamma --N 256 --replay 10000
python evaluate.py --controller gamma --N 8 --replay 10011
python evaluate.py --N 8 --replay 10011
# E2
python env.py --ood
python experiments/e2_ood.py
python experiments/e2_ood.py --plot-only
python experiments/e2_ood.py --gifs
# E3
python experiments/e3_modes.py
python experiments/e3_modes.py --plot-only
```

The long steps on the reference machine (AMD Ryzen 5 5500U, CPU only): `python collect_data.py` about 7.8 minutes, `python flow_policy.py` about 1.9 minutes, `python bc_mse.py` about 2.0 minutes, `python experiments/e1_samples.py` about 2 minutes for alpha and `--controllers gamma` about 6 minutes, `python experiments/e1_samples.py --split` about 1 minute, `python experiments/e2_ood.py` about 9 minutes, `python env.py --ood` about 33 s and `python flow_policy.py --toy` about 14 s. The `--plot-only` lines only redraw from the CSV files; `python experiments/e1_samples.py --plot-only` and `python evaluate.py --controller gamma --N 256` repeat results that later or earlier lines also write, and give the same files.

Every run is seeded: scenes by their seed, controllers by the scene seed (E3: by `E3_SEEDS`), and data splits, network weights, training noise and sampled chunks by fixed generator seeds. On the same machine and PyTorch build the commands reproduce the same numbers, except the milliseconds per control step; other hardware can differ in the last floating-point digits.

## Scene seeds

A scene is fully determined by its seed, and every seed range has one purpose. The ranges are defined once in `env.py` (`FIGURE_SEEDS`, `TUNE_SEEDS`, `TEST_SEEDS`, `TRAIN_SEEDS`, `E3_SEEDS`), and importing `env` raises an error if any two of them overlap.

- 0-4: figures and GIFs.
- 1000-1019: tuning of lambda and sigma.
- 10000-10199: the test set (200 scenes). Results are reported on it, and no parameter is ever tuned on it.
- 20000-20999: training demonstrations (1000 expert episodes).
- 30000-30209 (`E3_SEEDS`): controller seeds of the 210 E3 episodes only. The E3 scenes are not drawn from these seeds; they are copies of `symmetric_scene(offset)` that carry the seed so that each episode has its own controller seed.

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

Scene generators for distribution shift (used by E2):

- `make_scene(seed, n_obs=(3, 5), r_range=(0.5, 1.2))`: the obstacle count is drawn from `n_obs` (both ends included) and every radius from `r_range`. With the defaults every random draw is the same call in the same order as before, so `make_scene(seed)` returns exactly the scenes of the earlier sessions (checked on the 1200 test and training scenes, and by the regression check below). Other ranges often need a scene restart, which continues the same generator, so the same seed then usually has a different start and goal: with 8 obstacles or radii 1.2-1.8 m only about 16% of the test seeds keep the nominal start and goal.
- `rotate_scene(scene)`: the scene rotated by 90 degrees counter-clockwise about the world centre, (x, y) -> (10 - y, x) for start, goal and obstacle centres; radii, obstacle order and seed unchanged. The control problem is the same (isotropic cost, a square world and a control box that maps onto itself), but the observation is in world coordinates, so the goal is now above the start instead of to its right.

### `python env.py --ood`

The four E2 scene conditions (`OOD_CONDITIONS`): `nominal` (`make_scene(seed)`), `many` (`n_obs=(8, 8)`), `large` (`r_range=(1.2, 1.8)`) and `rotated` (`rotate_scene(make_scene(seed))`). About 33 s.

- Prints a regression check: for the first stored state of each of the 995 episodes in `data/demos.npz`, `encode_obs(state, make_scene(scene_seed))` against the stored observation (largest difference 0.0).
- For the 200 test seeds under each condition, prints the range of obstacle counts and radii, the mean start and goal, and the share of scenes whose initial observation (robot at rest at the start) has at least one of its 18 numbers outside the min-max range of the 44966 training observations, with the features most often outside:

| Condition | Obstacles | Radius (m) | Out of range | Most often |
|---|---|---|---|---|
| nominal | 3-5 | 0.50-1.20 | 3.0% | gy, o1r (edge effects of 1e-4 m on radii) |
| many | 8 | 0.50-1.20 | 4.0% | gy |
| large | 3-5 | 1.20-1.80 | 100% | o1r-o4r |
| rotated | 3-5 | 0.50-1.20 | 96.5% | gy 90.5%, gx 35.5% |

  The share is a per-feature test only: it misses new combinations of in-range features, cannot see the obstacles beyond the 4 nearest (so `many` looks in range), checks only the first observation, and does not say whether the policy fails.
- Saves:
  - `results/e2_scenes.png` and `results/e2_scenes.pdf`: test seed 10000 under the four conditions.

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

### `python obs.py`

The observation that the learned policies receive. `encode_obs(state, scene)` returns 18 float32 values (`OBS_DIM`, names in `OBS_NAMES`):

- `px, py, vx, vy`: the state as it is, with absolute position and velocity.
- `gx, gy`: the goal relative to the robot, g - p.
- `o1x, o1y, o1r` to `o4x, o4y, o4r`: the `N_NEAREST = 4` obstacles nearest to the robot, each as its center relative to the robot, c - p, and its radius r. They are sorted by the distance to the obstacle's edge, ||c - p|| - r, so slot 1 is the obstacle the robot would hit first. A scene with 5 obstacles keeps the nearest 4. A scene with 3 fills slot 4 with a copy of the farthest real obstacle, so every slot always describes an obstacle that exists.

- Prints the 18 values with their names for scene 0 at its start state.
- Saves:
  - `results/obs_check.png`: two scenes with a dashed line from the start to each encoded obstacle, labeled with its slot number(s). The centers are decoded from the observation, so the figure checks the encoding itself. Left: scene 0 (3 obstacles, slot 4 repeats slot 3). Right: the first scene with 5 obstacles whose order by edge distance differs from the order by center distance (seed 18). There, the larger obstacle with the farther center takes slot 1, and the farthest obstacle gets no slot.

### `python collect_data.py --symmetric`

Multimodality check of the expert, run before any demonstrations are collected. `env.symmetric_scene()` is a hand-made scene that is exactly mirror-symmetric about y = 5: start (1, 5), goal (9, 5), a blocker of radius 1 at (5, 5) and two obstacles of radius 0.6 at (7, 8) and (7, 2). `symmetric_scene(offset)` shifts the blocker by `offset` in y, and both versions are checked against the same border, clearance and gap rules as random scenes. The expert runs on this scene with seeds 0-19. `passing_side` decides whether each path passed left (+1) or right (-1) of the blocker, from the sign of (goal - start) x (p - c) at the path point closest to the blocker center c.

- Prints outcome, steps and passing side per seed, the left and right counts, and the exact two-sided binomial p-value of the counts under a fair coin. With exact symmetry and Gaussian noise each side has probability 1/2. A count of 5 or fewer on one side (p < 0.05) points to an asymmetry in the code.
- Saves:
  - `results/expert_symmetric.png`: the 20 paths on the symmetric scene, left passes in blue and right passes in orange.

### `python collect_data.py --check`

Records (observation, plan) pairs from the expert on the first three training scenes (seeds 20000-20002) and checks them. A `Recorder` wraps the expert and keeps the `reset(scene)` / `act(state)` interface. At every control step it stores the observation `encode_obs(state, scene)` [18], the state [4], and the expert's full 16-step plan [16, 2] from that same state, taken before the warm-start shift. `collect_episode(scene, seed)` returns these as float32 arrays `obs` [T, 18], `act` [T, 16, 2] and `state` [T, 4], with the outcome, the number of steps and the passing side.

- Prints, per episode: outcome, steps, passing side, seconds per episode, the array shapes and dtypes, and the largest |act[:, 0] - executed input|. That value is 0, because the first control of every stored plan is the control that was applied.
- Saves:
  - `results/demo_chunks.png`: the executed path of seed 20000 and every 8th stored plan, each rolled out from its own stored state.

### `python collect_data.py`

Collects the demonstration dataset. The expert runs on the first `--episodes` training scenes (default all 1000, seeds 20000-20999), with the expert's random seed equal to the scene seed, so every episode can be reproduced. Only successful episodes are kept; collisions and timeouts are counted, and their seeds are printed. The full run takes about 7.8 minutes on the reference machine. It keeps 995 of the 1000 episodes (44966 pairs, 491 passing left of the first obstacle and 504 right, 8.4 MB). The 5 dropped episodes (seeds 20048, 20091, 20093, 20361, 20443) are all collisions with the world border next to the goal, the same failure as in test scenes 10032 and 10097.

Options:

- `--episodes 1000`: number of training seeds, starting at 20000.
- `--out demos.npz`: file name under `data/` (created if missing; `data/` is not tracked by git).

Prints a progress line every 50 episodes (elapsed time and estimated time left), the dropped episodes by type, and a summary of the saved file.

Saves `data/<out>`, written with `np.savez_compressed`. The dataset is not in the repository (`data/` and `*.npz` are ignored by git). Regenerate it with `python collect_data.py`, which replays the expert on the training seeds in about 7.8 minutes; because every episode is seeded, the file comes out identical on the same machine and PyTorch build (other hardware can differ in the last floating-point digits). M is the number of (observation, plan) pairs and E the number of kept episodes:

| Key | Shape, type | Content |
|---|---|---|
| `obs` | [M, 18] float32 | `encode_obs(state, scene)` at each control step: p (m), v (m/s), g - p (m), then 4 x (c - p (m), r (m)) |
| `act` | [M, 16, 2] float32 | the expert's full plan from that state, in m/s^2, taken before the warm-start shift |
| `state` | [M, 4] float32 | the state the plan starts from: p (m), v (m/s) |
| `episode` | [M] int32 | index of the pair's episode in the per-episode arrays (0 to E-1) |
| `step` | [M] int32 | control step within the episode (0 to steps - 1) |
| `scene_seed` | [E] int32 | scene seed of each kept episode |
| `side` | [E] int32 | passing side of the first obstacle: +1 left, -1 right |
| `steps` | [E] int32 | length of each kept episode |
| `obs_mean`, `obs_std` | [18] float32 | mean and standard deviation of `obs` over all pairs (std floored at 1e-6) |
| `act_scale` | scalar float32 | U_MAX = 2; actions are normalized as `act / act_scale` |

Observations are normalized as `(obs - obs_mean) / obs_std`.

`python collect_data.py --episodes 20 --out demos_small.npz` makes a small file (20 episodes, about 880 pairs) for quick tests of the training code.

### `python collect_data.py --inspect`

Looks at a saved dataset (`data/demos.npz`, or the file given with `--out`) before any training.

- Prints:
  - the number of pairs M and episodes E, and the steps per episode (mean, min, max);
  - the left/right counts of the passing side, with the 95% range expected for a fair coin, E/2 +- 1.96 sqrt(E)/2;
  - `obs_mean` and `obs_std` next to the observation names;
  - the fraction of stored states closer than 0.15 m to the world border, and the largest stored speed;
  - the fraction of normalized action values with |a / u_max| > 0.95 (overall, per axis, and at the first and last chunk positions);
  - the mean |a| at each chunk position.
- Saves:
  - `results/demos_overview.png`: (a) all stored positions as a 2D histogram over the world, on a log color scale; (b) a histogram of all normalized action values a / u_max; (c) the mean |a_k| over the dataset at each chunk position k = 0..15, one line per axis.

For `data/demos.npz`: 491 passes left and 504 right (fair-coin range 467-528). 1.8% of the stored states are within 0.15 m of the border, and the largest speed is 5.3 m/s. 12% of all action values are within 5% of the control limit (31% at chunk position 0, 1% at position 15). The mean |a_k| falls from 1.62 to 0.30 m/s^2 in x and from 1.18 to 0.29 m/s^2 in y between the first and the last chunk position.

### `python flow_policy.py --check`

The core of conditional flow matching (Lipman et al. 2023) for action chunks. A chunk is a flattened 16-step plan, a vector of 32 normalized controls.

- `mlp(in_dim, out_dim)`: 3 hidden layers of 256 units with SiLU, then a linear output layer (also used by the behavior-cloning baseline).
- `time_features(tau)`: tau, sin(k pi tau) and cos(k pi tau) for k = 1..8.
- `VelocityNet(obs_dim, act_dim)`: the velocity field v(obs, a, tau), an `mlp` applied to the concatenation of the observation, the current chunk a and the time features. `obs_dim` may be 0 for unconditional toy problems.
- `flow_matching_loss(velocity, obs, a1)`: one loss per row. It draws noise a0 ~ N(0, I) and tau ~ U[0, 1], forms the point a_tau = (1 - tau) a0 + tau a1 on the straight line from noise to data, and returns the mean squared error between v(obs, a_tau, tau) and a1 - a0. tau = 0 is noise, tau = 1 is data.
- `sample(velocity, obs, act_dim, n_steps=10)`: starts from a0 ~ N(0, I) and takes 10 Euler steps a <- a + v(obs, a, k/10) / 10, k = 0..9, ending at tau = 1. With `return_path=True` it returns all 11 intermediate points.

The check prints:

- the parameter count of `VelocityNet(18, 32)` (157216) and its output shape for a batch of 5;
- for the exact velocity field of a dataset with a single chunk c, v(a, tau) = (c - a) / (1 - tau): the largest distance of 100 samples from c (1.2e-7, float32 rounding) and its mean loss (about 1e-13). Both are zero up to rounding, because this field is the true flow of that dataset;
- the mean loss of the untrained network on random chunks in [-1, 1] (1.335). A zero field gives E||a1 - a0||^2 / 32 = 1/3 + 1 = 1.333.

### `python flow_policy.py --toy`

A 2D toy with two modes, to see what flow matching does that MSE regression cannot. The data are two equally likely Gaussians at (-2, 0) and (2, 0) with standard deviation 0.3, drawn fresh for every batch (`toy_batch`).

- Trains `VelocityNet(0, 2)` (no observation) on the flow-matching loss: Adam, learning rate 1e-3, batch 512, 3000 steps, about 14 s on the reference machine. Prints the batch loss every 500 steps, then the loss of the trained network on 200000 fresh rows (1.493) next to the loss of the exact marginal velocity field of this distribution, computed in closed form by `toy_exact_velocity` (1.476). The exact field is the minimum of the loss, so the network is within about 1% of the best possible value. The loss cannot go below it because the noise and the data point of a training row are not recoverable from the point a_tau: 0.471 of the floor remains even for a single mode, and the rest comes from not knowing which mode a point will end in.
- Trains the MSE baseline, `mlp(1, 2)` on a constant input of zeros, for 2000 steps. Its output is the data mean, about (0, 0), between the two modes, and its final loss (2.10) is the data variance per axis (2.09).
- Draws 1000 flow samples (10 Euler steps, generator seed 0): 51.8% end left of x = 0 and 2.1% in the gap |x| < 1.
- Saves:
  - `results/fm_toy.png`: (a) 1000 data points and the MSE output; (b) the 1000 flow samples, colored by the side where they end, with the MSE output; (c) the x-coordinate of 100 sample paths against tau, colored by the side where each ends.

### `python flow_policy.py --small`

Checks the data loading and the training loop on `data/demos_small.npz` (make it first with `python collect_data.py --episodes 20 --out demos_small.npz`). Saves nothing.

- `load_demos(path)`: observations z-scored with the stored `obs_mean` and `obs_std` [M, 18]; actions divided by `act_scale` and flattened row by row [M, 32] (u0x, u0y, u1x, u1y, ...).
- `split_episodes(episode, val_frac=0.05, seed=0)`: a seeded permutation of the episode ids; the first max(1, round(0.05 E)) episodes are held out, with all of their pairs.
- `train(model, batch_loss, data, train_idx, val_idx, epochs)`: Adam (learning rate 1e-3, batch 256) with a cosine decay of the learning rate to 0 over all steps, the training pairs reshuffled every epoch. After every epoch, the validation loss is computed in eval mode with the same noise every time. The weights of the epoch with the lowest validation loss are kept and loaded back at the end. `batch_loss(model, obs, act, gen)` returns one loss per row; flow matching passes `flow_matching_loss`.
- Prints the split (848 training pairs from 19 episodes, 32 validation pairs from 1 episode), the mean and standard deviation of the normalized training observations (about 0 and 1), the largest normalized |act| (1.000, the control limit), a log line for epoch 1 and every 10th, and the full history. Over 20 epochs the training loss falls from 1.34 to 1.04 and the validation loss from 1.35 to 1.07, in under a second.

### `python flow_policy.py`

Trains the flow-matching policy `VelocityNet(18, 32)` on all demonstrations in `data/demos.npz` for 200 epochs with the defaults of `train()` (Adam, learning rate 1e-3 with cosine decay to 0, batch 256, seed 0). 50 of the 995 episodes (2306 pairs) are held out for validation. Training takes about 1.9 minutes on the reference machine (CPU).

The checkpoint `checkpoints/flow.pt` is not in the repository. The training is seeded (data split, initial weights, shuffling and noise), so `python flow_policy.py` regenerates it from `data/demos.npz` in about 1.9 minutes; run `python collect_data.py` first if `data/demos.npz` is missing.

- Prints the split, a log line for epoch 1 and every 10th, the best epoch (197, validation loss 0.269), the total time, and the validation loss in 10 equal tau bins (`val_loss_by_tau`: every held-out pair is evaluated with tau drawn inside each bin, with the fixed validation noise). The loss rises from 0.10 in the first bin to 0.66 in the last.
- Saves:
  - `checkpoints/flow.pt` (0.6 MB; `checkpoints/` is not tracked by git): the kind (`"flow"`), the weights of the best epoch, the network config (obs_dim, act_dim, HIDDEN, N_LAYERS, N_FREQ), `obs_mean` and `obs_std`, `act_scale`, H, the held-out episode ids, the loss history, the best epoch and the training settings. It contains only tensors and plain Python values, so `torch.load` reads it with its default `weights_only=True`; `load_flow()` rebuilds the network from it. A checkpoint without a kind is read as a flow checkpoint.
  - `results/fm_training.png`: (a) training and validation loss per epoch on a log axis, with the best epoch marked; (b) the validation loss per tau bin.

Options:

- `--plot-only`: redraw `results/fm_training.png` from `checkpoints/flow.pt` without training. Panel (b) is recomputed from the saved weights and the held-out episodes of `data/demos.npz`, and gives the same numbers.

### `python flow_policy.py --check-chunks`

Offline check of the trained policy against the expert, without running any episode. The check is `check_chunks(policy, fig_name)` and works with any policy that has `chunks()`; `python bc_mse.py --check-chunks` runs the same check on the BC baseline. `load_policy(path)` builds a `FlowPolicy` from `checkpoints/flow.pt`. Its `chunks(obs, n, gen)` takes one raw observation [18], normalizes it, samples n chunks with 10 Euler steps, clips them to [-1, 1], multiplies by `act_scale` and returns [n, 16, 2] in m/s^2.

- Takes 500 held-out pairs of `data/demos.npz` (from the checkpoint's 50 held-out episodes, seeded choice). For each, it rebuilds the scene, samples one chunk from the pair's observation, and rolls out both that chunk and the stored expert chunk from the stored state for 16 steps. It compares their `trajectory_cost` and whether each rollout collides (real collision check, no margin).
- Prints:
  - the median and 90th percentile of the cost ratio policy / expert (1.005 and 19.2), and how often the sample is cheaper (38%);
  - the collision fraction within 16 steps: policy 24.2%, expert 0%;
  - the mean distance between the first sampled control and the expert's first control (0.64 m/s^2).

  Nearly all colliding samples hit an obstacle, not the border. They do so where the expert's own chunk passes within 0.3 m of an obstacle, which happens in about half of the held-out states because the expert follows the 0.15 m cost margin. Collisions start 3-4 steps into the chunk, once the control errors have integrated into position errors.
- Saves:
  - `results/fm_chunks.png`: four held-out states within 2 m of the blocker's edge, each with 20 sampled chunks (thin) and the expert's chunk (thick), rolled out from the stored state.

### `python bc_mse.py`

The behavior-cloning baseline: the same MLP as the flow policy without the noisy chunk and time inputs, `mlp(18, 32)` (144672 parameters), regressing the normalized expert chunk directly with the mean squared error over its 32 numbers. It is trained with the same `train()`, split, settings and seed as `python flow_policy.py` (200 epochs, best validation epoch kept), so the two are directly comparable. Training takes about 2.0 minutes on the reference machine (CPU).

- Prints the split, a log line for epoch 1 and every 10th, the total time and the best epoch. The validation MSE is lowest at epoch 10 (0.086) and then rises to 0.125 while the training MSE keeps falling to 0.040: the network starts to memorize the training scenes (which side the expert took, and the noise of its plans) after about 10 epochs, and the best-epoch weights are the ones kept.
- Saves:
  - `checkpoints/bc_mse.pt` (0.6 MB, not in the repository): the same keys as `checkpoints/flow.pt`, with kind `"bc"` and a config without `n_freq`. `python bc_mse.py` regenerates it from `data/demos.npz` in about 2.0 minutes.
  - `results/bc_training.png`: training and validation MSE per epoch on a log axis, with the best epoch marked.

`load_bc_policy(path)` builds a `BCPolicy` from the checkpoint. Its `chunks(obs, n, gen)` has the same interface as `FlowPolicy.chunks`: it normalizes the raw observation, runs the network once, clips to [-1, 1], multiplies by `act_scale` and returns the single chunk repeated n times as [n, 16, 2] in m/s^2. `gen` is ignored, because the regressor is deterministic.

### `python bc_mse.py --check-chunks`

The offline check of `python flow_policy.py --check-chunks` with the BC chunk in place of a flow sample, on the same 500 held-out pairs.

- Prints the cost ratio BC / expert (median 1.036, 90th percentile 19.0, BC cheaper in 20%), the collision fraction within 16 steps (BC 23.0%, expert 0%) and the mean distance between the first actions (0.56 m/s^2). The held-out MSE of BC (0.086) is lower than that of one flow sample (0.144) and equal to that of the mean of 20 flow samples (0.087): the regressor predicts the conditional mean, while the flow policy samples around it.
- Saves:
  - `results/bc_chunks.png`: the four held-out states of `results/fm_chunks.png`, each with the BC chunk (thin) and the expert's chunk (thick).

### `python controllers.py`

The shared controller interface and factories. `controllers.py` defines the `Controller` protocol (`reset(scene)`, `act(state) -> u`) and the `CONTROLLERS` dictionary that scripts use to pick a controller by name:

- `alpha`: `make_alpha(N=256, seed=0, lam=1.0)`, Gaussian MPPI with the locked settings, only N and the seed changed; `lam` sets the temperature lambda for E3, and its default is the locked value.
- `expert`: `make_expert(seed=0)`, the same MPPI with N = 2048 and 3 updates per step.
- `beta`: `make_beta(seed=0)`, the flow policy of `checkpoints/flow.pt` used directly as a controller.
- `bc`: `make_bc(seed=0)`, the BC baseline of `checkpoints/bc_mse.pt`.
- `gamma`: `make_gamma(N=256, seed=0, frac=POLICY_FRACTION, lam=1.0)`, guided MPPI with K = round(frac * N) of its N samples from the flow policy; `lam` as for alpha.

`beta` and `bc` are `PolicyController(policy, seed)` objects. At every control step `act(state)` encodes the observation, takes one chunk with `policy.chunks(obs, 1, gen)` and executes only its first action (the action horizon is 1: the policy plans 16 steps and replans at every step). Each controller owns a `torch.Generator` seeded with its seed, so an episode depends only on the scene and the seed. BC is deterministic, so its seed changes nothing. `get_policy(path)` loads a checkpoint as a `FlowPolicy` or `BCPolicy` according to its kind and caches it, so each file is read once per process.

`gamma` is a `GuidedMPPI(cfg, policy, n_policy)`, a subclass of the MPPI controller that changes only where the samples of one update come from. With `POLICY_FRACTION = 0.5` and N = 256, each update uses:

- K = N/2 = 128 policy chunks, `policy.chunks(obs, K, gen)` from the current observation, drawn with the controller's own generator;
- N - K = 128 Gaussian samples around the previous (warm-started) plan U, clamped to the control limits, exactly as in alpha.

The rest of the update is alpha's, unchanged: each sample's cost S_k, weights w_k proportional to exp(-S_k / lambda), and U <- U + sum_k w_k (V_k - U), which equals the weighted average sum_k w_k V_k of the sampled sequences. The weights need no density of the flow policy, because the base distribution of the update is taken to be the sampling mixture itself (Williams et al. 2018, Sec. III-D2). A policy chunk that hits an obstacle pays the collision penalty and gets practically zero weight, so the cost filters the policy's mistakes. Besides MPPI's `X`, `S`, `w` and `ess`, the debug of each update holds `n_policy` (K), `w_policy` (the total weight of the K policy samples) and `best_policy` (1 if the cheapest sample is a policy sample); the properties `mean_w_policy` and `mean_best_policy` give their means over the episode. With `n_policy = 0` no policy call is made and the Gaussian draw is the same as alpha's, so the controller reproduces alpha bit for bit. Guided MPPI runs on the CPU, like the flow policy. Internally, `_sample(x)` draws the N sequences (the K chunks first, then the Gaussian ones) and `_score(x, V)` computes the rollouts, costs, weights, the debug values and the running sums, so subclasses can reuse both.

`make_gamma_refine(N=256, seed=0, n_refine=2, lam=1.0, frac=POLICY_FRACTION)` builds a `RefinedGuidedMPPI(cfg, policy, n_policy, n_refine)`, the "pick and refine" variant used in E3 (not in `CONTROLLERS`). Each update draws and scores the same N samples as gamma (same debug values and `w_policy` sums), but instead of averaging them it keeps only the cheapest, U = V[argmin S], the coarse-to-fine idea of Xue et al. 2024 (Sec. III-B). It then runs `n_refine` Gaussian MPPI iterations around U, each with N new samples from the controller's generator: V2 = clamp(U + sigma eps), weights w2 proportional to exp(-S2 / lambda), U <- U + sum_k w2_k (V2_k - U). One control step therefore costs N (1 + n_refine) rollouts and the same K policy chunks as gamma.

`POLICY_FRACTION = 0.5` was checked on the tuning scenes with `python experiments/e1_samples.py --split`: 0.25 and 0.5 tie on successes (57 of 60), 0.25 is cheaper by less than one standard error, and 0.5 was kept.

- Runs alpha (N = 256, seed 0) on scene 0 twice, each time with a fresh controller, then the expert once, then beta twice with seed 0, beta once with seed 1 and BC once. Then gamma (N = 256) twice with seed 0 and once with seed 1, and guided MPPI with `n_policy = 0` against alpha (N = 256, seed 0). Prints outcome, steps, mean ESS ("-" for the policies, which have none) and milliseconds per control step for each run, for gamma also the episode means of `w_policy` and `best_policy`, and whether the repeated alpha, beta and gamma trajectories are identical (they are: same scene, same seed) and whether the `n_policy = 0` run is identical to alpha (it is).
- On scene 0, gamma succeeds in 32 steps with seeds 0 and 1 (alpha: 53, the expert: 32); the policy samples carry 98% of the weight and the cheapest sample is a policy sample at every step.
- Saves nothing.

### `python controllers.py --modes`

The two passing modes of the flow policy against the average of the BC regressor, on the mirror-symmetric scene (`symmetric_scene()`, start (1, 5) at rest).

- Prints the number of flow chunks (out of 50, seed 0) from the start that end above and below y = 5 (46 and 4), BC's mean a_y over its chunk (-0.18 m/s^2, almost straight ahead), the outcome and passing side of beta with seeds 0-19 (15 left, 5 right, 3 successes) and BC's outcome (collision with the blocker after 19 steps).
- The split is uneven although the scene is symmetric because the observation is not: the two side obstacles are at the same edge distance, so the stable sort keeps them in index order, and the padding copies the last one, the lower obstacle, into the fourth slot. Swapping the two side obstacles in the scene moves the flow policy from 83% to 35% left passes (2000 chunks). BC's chunk points straight ahead because the MSE minimizer is the mean of the two modes.
- Saves:
  - `results/modes_symmetric.png` and `results/modes_symmetric.pdf`: (a) open loop: the 50 flow chunks rolled out from the start, colored by side, and BC's chunk as a thick black line; (b) closed loop: the 20 beta episodes colored by passing side and the BC episode in thick black, collisions marked.

### `python evaluate.py`

Evaluates one controller on the test scenes. Each episode uses a fresh controller seeded with the scene seed.

Options:

- `--controller {alpha, bc, beta, expert, gamma}`: the controller (default `alpha`).
- `--N 256`: samples per update, alpha and gamma only (default 256); an error for the other controllers.
- `--seeds {test, tune}`: the 200 test scenes or the 20 tuning scenes (default `test`).
- `--n-scenes 200`: evaluate on the first n scenes of the set (default all).
- `--replay SEED`: rerun the single episode on scene SEED exactly as in the evaluation, print it step by step and save it as a GIF, instead of evaluating.

The run is named `alpha_N<N>`, `gamma_N<N>`, `expert`, `beta` or `bc`, with the suffix `_tune` on the tuning scenes (e.g. `expert_tune`), so a tuning run never replaces a test-set result.

- Prints a summary: success, collision and timeout rates; a 95% Wilson interval for the success rate; mean cost and mean steps of successful episodes with their standard errors; mean ESS (nan for the policies); milliseconds per control step (total time over total steps); and the wall-clock time. It then prints the collisions grouped by hit (wall, obstacle 0, obstacle 1, ...), each with its count and the median step at which it happens, and, for gamma, the mean of `w_policy` over the episodes. For the expert it also prints the data-collection estimate: 1000 training episodes x mean steps x milliseconds per step, in minutes, and the expected number of (observation, chunk) pairs.
- The episode cost is the shared step cost summed over the executed path, pairing each input u_t with the state x_{t+1} it produces. Cost and steps are averaged over successful episodes only, so compare success rates first: a controller that fails on hard scenes is averaged over easier ones.
- Saves:
  - `results/eval/<run>.csv`: one row per episode with controller, parameters (e.g. `N`), scene seed, outcome, hit, steps, episode cost, mean ESS (empty for controllers without ESS), `w_policy` (gamma only: the mean over the episode's updates of the policy samples' total weight; empty for the other controllers) and milliseconds per control step. The summary row has no `w_policy`.

The hit column says what a collision hit, read from the final position of the episode (the first state in collision, checked without the cost margin): the index of the obstacle whose edge it is inside, or `wall` if it left the world. It is empty for a success or a timeout. The index is the obstacle's row in `scene.obstacles`; obstacle 0 is always the blocker on the start-goal line, while 1-4 are the other obstacles in placement order and have no fixed meaning across scenes. CSVs written before the column existed have no hit column until the run is repeated.
  - `results/eval_summary.csv`: one row per run with the summary above. Rerunning a run replaces its own row; the rows of other runs are kept.

With `--replay SEED`:

- Prints one line per step: speed, distance to the nearest obstacle edge (negative inside), distance to the nearest wall, the control and, for MPPI, the ESS of the plan made at that state (for gamma also `w_policy`); then the outcome and, for a collision, the hit.
- Saves:
  - `results/replay/<run>_<SEED>.gif`: the episode in real time. MPPI frames are drawn like `results/mppi_episode.gif`. Gamma frames draw the policy samples in green and the Gaussian samples in blue, up to 64 of each with the five heaviest of each group darker, and the text box adds the step's policy weight share. Policy frames show the executed chunk rolled out from the current state and a text box with the step and the chunk's first action; for beta they also show 16 more chunks sampled from the same observation (not for gamma, whose frames show its own samples). These come from a separate generator and are drawn after the episode, so the replayed episode is the same as in the evaluation.
  - `results/replay/<run>_<SEED>_last10.png`: the last 9 control steps and the outcome frame side by side.

The expert collides in test scenes 10032 and 10097 because it approaches the wall faster than it can brake within its 1.6 s horizon; failed expert episodes are dropped from the demonstrations.

Used directly as controllers, both policies fail on most test scenes: beta succeeds in 13.5% and BC in 23.0%, against 100% for alpha and 99% for the expert. Nearly all failures are collisions with an obstacle around steps 14-21, at about 3.6 m/s; about half are with the blocker and half with another obstacle, and only BC hits the wall (4 times). Both policies do as badly on training scenes, so this is not a test-set effect: small action errors move the state away from the expert's states, where the policy is worse (the compounding error of Ross et al. 2011). The replays of scenes 10002 and 10000 show the two failure types. In 10002 beta takes the expert's route but descends too slowly and reaches the blocker too high; from step 8 every sampled chunk collides, while the expert could still plan around it until step 13. In 10000 both policies take a route through obstacle 3 that the expert drops after two steps; beta's sampled chunks collide from step 2. In both cases the colliding chunks are visible many steps before the impact, which is what the MPPI cost can filter.

Gamma (N = 256) succeeds on all 200 test scenes with a mean cost of 1182.6 +- 18.7, against 1260.3 for alpha and 1164.9 for the expert, in 44.8 steps on average (alpha 46.6, expert 44.7), at about 7 ms per control step. Its mean ESS is 72 (alpha 31) and the policy samples carry 87% of the weight on average: the policy proposes the route and the Gaussian samples refine it or take over when every chunk is bad. It succeeds on 10002 and 10000, the two scenes of the beta replays, because the colliding chunks get no weight. With N = 8 it can still crash where alpha does not: in 10011 the expert-like chunks build up speed (3.6 m/s at the impact, against at most 2.4 m/s for alpha) until, from step 20, none of the 8 samples is collision-free.

### `python experiments/e1_samples.py`

Experiment E1: how success, cost and time per control step depend on the number of samples N. Runs alpha and gamma with N in {8, 16, 32, 64, 128, 256, 1024} on all 200 test scenes, through the same code as `evaluate.py` (about 2 minutes for alpha and 6 minutes for gamma on the reference machine).

- Prints a table per controller and N: success, collision and timeout rates, mean cost and steps of successful episodes with standard errors, mean ESS, ESS / N, milliseconds per control step and, for gamma, the mean `w_policy`.
- Prints the paired table: for each N, on the scenes both controllers solve, the mean cost difference with its standard error and the share of those scenes where the first controller is cheaper, for gamma - alpha, gamma - expert and alpha - expert. A negative difference means the first controller is cheaper. Because both costs come from the same scene, the scene-to-scene spread cancels and the paired standard error is much smaller than that of each mean cost.
- Saves:
  - `results/eval/<controller>_N<N>.csv` and the matching rows of `results/eval_summary.csv`, as `evaluate.py` does.
  - `results/e1_alpha.csv` and `results/e1_gamma.csv`: the seven summaries of each controller, one row per N; the gamma file also has the mean `w_policy` (mean over episodes).
  - `results/e1_paired.csv`: the paired table, one row per N.
  - `results/e1_samples.png` and `results/e1_samples.pdf`: (a) success rate with 95% Wilson intervals, (b) mean cost of successful episodes with standard errors, (c) milliseconds per control step on a log axis, all against N on a log2 axis, with alpha in blue and gamma in orange. The expert (from the `expert` row of `results/eval_summary.csv`) is a dashed horizontal line in all three panels and beta (the `beta` row) a dotted line in panels (a) and (c), labeled "policy alone"; beta has no N and its cost over 13.5% successes is not comparable, so it is not in panel (b). One legend below the panels.

Options:

- `--controllers alpha gamma`: the controllers to run (default both); the others are read from their `results/e1_*.csv`.
- `--plot-only`: run nothing and redraw the tables and the figure from the CSV files.
- `--split`: instead of E1, choose the share of policy samples for gamma on the 20 tuning scenes. Runs alpha and gamma with fractions 0.25, 0.5, 0.75 and 1.0 at N in {8, 32, 256} (about 1 minute), prints one table (N, controller, fraction, successes, collisions, mean cost +- SE, mean ESS, mean `w_policy` weighted by steps, milliseconds per step), sums the successes per fraction over the three N, picks the most successes with ties going to the lowest mean cost, and prints the pick next to `POLICY_FRACTION`. Saves `results/e1_split.csv` and nothing in `results/eval/`. With fraction 1.0 there is no Gaussian sample left, the plan no longer refines itself, and gamma collides in 9 of 20 scenes at N = 8.

Run `python evaluate.py --controller expert` and `python evaluate.py --controller beta` first so that the figure includes the expert and beta lines.

Results: gamma is cheaper than alpha at every N (paired difference -154 at N = 8, -78 +- 7 at 256, -56 +- 4 at 1024, cheaper on 83-96% of the scenes) and matches the expert from N = 256 (+11.8 +- 8.0 at 256, -3.4 +- 5.4 at 1024). Its success rate equals alpha's from N = 32 on but is lower at N = 8 (90.5% against 96.0%). Each policy sample costs a 10-step Euler integration, so at equal N gamma is 2.6-4.7 times slower per step; at an equal time budget below about 3 ms per step alpha is as good or better, and gamma pays off above about 4 ms (N >= 128), where it reaches costs that alpha does not reach with N = 1024.

### `python experiments/e2_ood.py`

Experiment E2: the controllers under distribution shift of the scenes. Runs alpha and gamma with N = 64 (`E2_N`), beta and the expert on the 200 test seeds under the conditions `many`, `large` and `rotated` (see `python env.py --ood`), through `evaluate()`, so each scene gets a fresh controller seeded by the scene seed (about 9 minutes, most of it the expert). The nominal condition is read from the test-set runs `results/eval/alpha_N64.csv`, `gamma_N64.csv`, `beta.csv` and `expert.csv` and is never rerun; nothing is written to `results/eval/` or `results/eval_summary.csv`.

- Prints per condition (nominal first) and controller: success rate with its 95% Wilson interval, collision and timeout rates, mean cost of successes +- SE, mean steps, mean ESS, milliseconds per step and, for gamma, the mean `w_policy`; per condition the paired cost difference gamma - alpha on the scenes both solve (mean +- SE and the share where gamma is cheaper) and the collisions grouped by hit. The old `results/eval/expert.csv` has no hit column, so the nominal expert collisions are not grouped.
- Saves:
  - `results/e2/<condition>_<controller>.csv`: one row per episode, with the columns of `results/eval/`.
  - `results/e2_ood.csv`: one row per condition and controller with the summary, `mean_w_policy` and, on the gamma rows, the paired columns `n_paired`, `diff_ga`, `se_ga`, `cheaper_ga`.
  - `results/e2_ood.png` and `results/e2_ood.pdf`: (a) success rate per condition, one bar per controller with Wilson intervals (alpha blue, beta purple, gamma orange, expert white with a black edge); (b) the paired cost difference gamma - alpha per condition +- SE, with a line at 0 (below: gamma cheaper); (c) gamma's mean `w_policy` per condition, with a dashed line at the policy share of the samples, 0.5.

Options:

- `--conditions many large rotated` and `--controllers alpha gamma beta expert`: what to run (default all). The report and the figure always cover every CSV on disk, so `results/e2_ood.csv` stays complete.
- `--plot-only`: run nothing; print the report and redraw the figure from the CSV files.
- `--gifs`: instead of the experiment, replays into `results/e2/replay/` (GIF and last-10-frames PNG, as `python evaluate.py --replay`): for each condition, the first test seed where beta collided and gamma succeeded (`<condition>_beta_<seed>`, `<condition>_gamma_<seed>`); for rotated, gamma's first timeout (`rotated_gamma_<seed>`), with its distance to the goal and speed at the last step, the step from which it stays within 0.6 m of the goal, and over its last 50 steps the mean `w_policy`, the range of S.min(), the mean gap median(S) - S.min() and the mean ESS; then alpha (N = 64) on the same scene (`rotated_alpha_<seed>`).

Results (success, cost of successes):

| Condition | alpha | gamma | beta | expert | gamma - alpha (paired) | gamma cheaper | gamma w_policy |
|---|---|---|---|---|---|---|---|
| nominal | 100%, 1332.2 | 100%, 1218.9 | 13.5%, 2244.4 | 99.0%, 1164.9 | -113.3 +- 15.6 | 93.0% | 0.845 |
| many | 100%, 1711.3 | 98.0%, 1625.8 | 5.5%, 3338.9 | 98.5%, 1444.9 | -71.3 +- 32.5 | 80.1% | 0.709 |
| large | 100%, 1587.9 | 100%, 1459.1 | 1.5%, 6436.2 | 99.5%, 1374.6 | -128.8 +- 11.1 | 87.5% | 0.728 |
| rotated | 100%, 1352.5 | 96.5%, 1263.7 | 3.0%, 2195.6 | 99.0%, 1173.7 | -81.5 +- 13.3 | 77.2% | 0.578 |

The policy alone collapses under every shift, while gamma loses at most 3.5 points of success and stays cheaper than alpha under every condition. The weight of the policy samples falls as the scenes move away from the training data (to 0.58 when rotated, close to their 0.5 share of the samples), so the Gaussian half carries more of the update; this is why gamma degrades gradually. Gamma's failures: on many 3 collisions with an obstacle and 1 with the wall; on rotated 4 wall collisions late in the episode, 1 obstacle collision and 2 timeouts. The replays (`--gifs`) show gamma succeeding on seed 10000 under all three conditions where beta collides after 13 (many), 29 (large) and 12 (rotated) steps. In gamma's rotated timeout (seed 10032) the robot stops 0.343 m from the goal, just outside the 0.3 m success radius, from step 44 on: the policy chunks there propose to hold still, they take 95% of the weight, and their cost differences near the goal (about 0.5-0.9) are below lambda = 1, so the update averages about 30 nearly equal "hold still" chunks. Alpha succeeds on the same scene in 54 steps.

### `python experiments/e3_modes.py`

Experiment E3: mode averaging. Where the two ways around an obstacle cost nearly the same, the MPPI update (a weighted average of the samples) can mix samples that pass on different sides into a plan that passes through the obstacle. E3 measures how often that happens and how the temperature lambda changes it.

- Scenes: `symmetric_scene(offset)` with the blocker shifted in y by each of 21 offsets from -0.3 to 0.3 m in steps of 0.03 m (`E3_OFFSETS`), 10 episodes per offset (`E3_PER_OFFSET`), 210 episodes per run. `e3_scenes()` gives the k-th scene the seed `E3_SEEDS[k]` (30000-30209), and each episode gets a fresh controller seeded by that seed. An offset of +0.3 m makes the right side (below the blocker) the shorter way.
- Controllers: alpha and gamma with N = 64 (`E3_N`) at each lambda in `E3_LAMBDAS` = (0.01, 0.1, 1, 10, 100), and the pick-and-refine variant (`make_gamma_refine`) with 1 and 2 refinement iterations (`E3_REFINE`) at lambda = 1. The runs are named `<controller>_lam<lambda>`, e.g. `alpha_lam0.01`, `gamma_lam10`, `refine1_lam1`, `refine2_lam1`.
- `sides(X, scene)` gives each rollout +1 (left) or -1 (right) by the rule of `passing_side`, at the rollout point closest to the blocker centre. Before the rollouts reach the blocker this is simply whether they end above or below its centre.
- `SplitRecorder(controller, scene)` wraps a controller with the `reset` / `act` interface and, after each `act` while the robot's x is still below the blocker centre's x, reads the update's samples, weights, costs and plan:
  - split: W_L is the total weight of the samples passing left, and split = min(W_L, 1 - W_L) (0: all weight on one side, 0.5: even); the episode keeps `max_split`.
  - blend: the plan, rolled out from the current state, enters the blocker (real check, no margin) while the cheapest sample does not. Its depth is the largest penetration of the plan into the blocker. The episode keeps the number of blends, the first blend step, `max_blend_depth` and the step of the deepest blend (`deepest_blend_step`).
  - For pick and refine the split is measured on the weights of the first stage, which no longer move the plan.

Options:

- `--controllers alpha gamma refine`: what to run (default all three).
- `--lambdas 0.01 0.1 1 10 100`: the lambdas of alpha and gamma (default `E3_LAMBDAS`); the refine runs always use lambda = 1.
- `--plot-only`: run nothing; print the report and redraw both figures from the CSV files.
- `--one-step`: instead of the experiment, one gamma update (N = 64) from the start of `symmetric_scene(0.0)` for each lambda and controller seeds 0-19. Prints per lambda the mean W_L, the number of seeds with min(W_L, 1 - W_L) > 0.2, the mean ESS, the mean `w_policy`, the mean |y - 5| at the end of the new plan, and the standard deviation of the end y of the 32 policy chunks (0.342 m). The ESS grows from 1.03 at lambda = 0.01 to 40.8 at lambda = 100 and the split seeds from 0 to 12 of 20, while the mean W_L stays at 0.78-0.83: lambda decides whether a seed commits to one side, not which side is preferred. At the start no rollout reaches the blocker (the rollouts end before x = 3.5 m, the blocker's edge is at x = 4 m), so the averaged plan stays in free space. Saves nothing.

The full run takes about 7.5 minutes on the reference machine (the two refine runs about 2 minutes).

Saves:

- `results/e3/<run>.csv`: one row per episode with the columns of `results/eval/` (`ms_per_step` includes the recorder's work) plus `lam`, `offset`, `side` (`passing_side` of the path), `max_split`, `blends`, `first_blend`, `max_blend_depth` and `deepest_blend_step`. `deepest_blend_step` was added after the first runs, so only `gamma_lam10.csv` has it until the other runs are repeated; the other columns of that file were checked to be identical before and after.
- `results/e3_modes.csv`: one row per run, sorted by controller and then lambda: the summary of `evaluate.py` (success, collision and timeout rates, cost and steps of successes with SE, ESS, milliseconds per step), the 95% Wilson interval of the collision rate, the share of episodes passing left, the number of episodes with `max_split` > 0.2, the total blends and the mean `w_policy`.
- `results/e3_lambda.png` and `results/e3_lambda.pdf`: against lambda on a log axis, alpha in blue and gamma in orange, pick and refine as open orange markers just right of lambda = 1 (1 then 2 iterations): (a) collision rate with its Wilson interval (solid) and timeout rate (dashed); (b) share of episodes passing left, with a dotted line at 0.5 and a dashed line at the policy's own left share (200 flow chunks from the start of each offset scene, generator seed 0, classified with `sides()` and averaged over the offsets; printed, 0.827); (c) mean cost of successes +- SE on a log axis.
- `results/e3_averaging.png` and `results/e3_averaging.pdf`: the episode of `gamma_lam10.csv` with the deepest blend (scene seed 30202, offset +0.30 m), rerun up to its `deepest_blend_step` (step 4, robot at (1.16, 5.03)). The controller's generator state and warm-start plan are copied there, and one update is made with lambda = 10 and one with lambda = 0.01, so both weight the same 64 samples; the script prints that the samples are identical and that the lambda = 10 update reproduces the episode's plan. (a) lambda = 10 and (b) lambda = 0.01: policy chunks in blue (left) or orange (right), Gaussian samples in grey, line width and opacity growing with w / max(w), the new plan rolled out as a thick dashed black line, W_L, W_R and the ESS in the titles; (c) the whole episode at lambda = 10 with the robot marked at that step.

Results (210 episodes per run):

| Controller | lambda | Success | Collision (95% CI) | Timeout | Cost of successes | Steps | ESS | Left | Split episodes | Blends | w_policy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| alpha | 0.01 | 100% | 0% (0-1.8%) | 0% | 1057.6 +- 2.3 | 45.3 | 1.0 | 54.3% | 2 | 0 | - |
| alpha | 0.1 | 100% | 0% (0-1.8%) | 0% | 1057.7 +- 2.2 | 45.3 | 1.2 | 53.8% | 10 | 0 | - |
| alpha | 1 | 100% | 0% (0-1.8%) | 0% | 1056.6 +- 2.5 | 47.5 | 9.8 | 53.3% | 52 | 0 | - |
| alpha | 10 | 100% | 0% (0-1.8%) | 0% | 1137.3 +- 3.8 | 68.9 | 37.4 | 51.4% | 162 | 1 | - |
| alpha | 100 | 74.3% | 0% (0-1.8%) | 25.7% | 2415.6 +- 26.7 | 110.6 | 58.3 | 50.0% | 201 | 0 | - |
| gamma | 0.01 | 100% | 0% (0-1.8%) | 0% | 988.7 +- 1.0 | 47.5 | 6.3 | 61.0% | 1 | 0 | 0.974 |
| gamma | 0.1 | 100% | 0% (0-1.8%) | 0% | 988.8 +- 1.0 | 48.1 | 16.5 | 60.0% | 24 | 2 | 0.976 |
| gamma | 1 | 100% | 0% (0-1.8%) | 0% | 988.0 +- 0.9 | 47.5 | 21.3 | 71.0% | 108 | 7 | 0.959 |
| gamma | 10 | 100% | 0% (0-1.8%) | 0% | 1008.6 +- 1.7 | 48.3 | 36.9 | 94.8% | 97 | 6 | 0.734 |
| gamma | 100 | 100% | 0% (0-1.8%) | 0% | 1166.2 +- 14.1 | 53.8 | 46.8 | 98.1% | 109 | 0 | 0.535 |
| refine1 | 1 | 100% | 0% (0-1.8%) | 0% | 993.3 +- 0.9 | 45.6 | 21.0 | 57.6% | 134 | 0 | 0.963 |
| refine2 | 1 | 100% | 0% (0-1.8%) | 0% | 994.0 +- 0.9 | 45.3 | 20.8 | 54.8% | 129 | 0 | 0.964 |

No run collides: 0 of 2520 episodes, so each run's collision rate is below 1.8% with 95% confidence. Mode averaging does occur. Gamma's plan enters the blocker while its cheapest sample does not 15 times, in 14 of its 1050 episodes, and in `e3_averaging.png` (a) the plan, a mix of one left policy chunk (W_L = 0.63) and Gaussian samples passing right (W_R = 0.37, ESS 2.3), ends 0.413 m inside the blocker, while the same samples at lambda = 0.01 give the left chunk alone, 0.228 m clear of it. The blends never became a collision because they all happen early: every gamma blend is at control step 2, 3 or 4, with the robot less than 0.2 m from the start and almost 3 m from the blocker's edge. In the deepest blend the plan is inside the blocker only at its last two steps, 1.5-1.6 s ahead. Only the first control of the plan is executed; the next updates charge the blended plan the collision penalty and the 0.15 m margin, and no gamma episode blends after step 4. Alpha blends once (lambda = 10, step 10): its samples are one Gaussian cloud around the previous plan, too narrow to hold collision-free samples on both sides of a 2 m blocker, so its weights split often (up to 201 episodes) without its plan entering the blocker. What lambda changes instead is the side and the cost. Gamma's left share rises from 61% to 98% as lambda grows, above the policy's own 83%: with flat weights the plan follows the majority of the chunks rather than the cheaper side. Alpha with flat weights (ESS 58 of 64 at lambda = 100) averages its noise to almost zero, barely improves its plan, and times out in 25.7% of the episodes, with 2.3 times the cost of its successes at lambda = 1; gamma's chunks are good plans on their own, so its cost rises only to 1166. Pick and refine removes the blends and passes left in 55-58%, close to alpha, but it costs about 5 more than gamma at lambda = 1 (paired over the 210 scenes of the CSV files, +5.4 +- 1.1 with 1 iteration, +6.0 +- 1.1 with 2, and 2 iterations no better than 1).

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
| `obs_check.png` | `python obs.py` |
| `expert_symmetric.png` | `python collect_data.py --symmetric` |
| `demo_chunks.png` | `python collect_data.py --check` |
| `fm_toy.png` | `python flow_policy.py --toy` |
| `fm_training.png` | `python flow_policy.py` (or `--plot-only` after it) |
| `fm_chunks.png` | `python flow_policy.py --check-chunks` (after `python flow_policy.py`) |
| `bc_training.png` | `python bc_mse.py` |
| `bc_chunks.png` | `python bc_mse.py --check-chunks` (after `python bc_mse.py`) |
| `modes_symmetric.png`, `modes_symmetric.pdf` | `python controllers.py --modes` (after `python flow_policy.py` and `python bc_mse.py`) |
| `demos_overview.png` | `python collect_data.py --inspect` (after `python collect_data.py`) |
| `eval/alpha_N256_tune.csv` and its row in `eval_summary.csv` | `python evaluate.py --seeds tune` |
| `eval/expert_tune.csv` and its row in `eval_summary.csv` | `python evaluate.py --controller expert --seeds tune` |
| `eval/alpha_N<N>.csv` for N in {8, 16, 32, 64, 128, 256, 1024}, their rows in `eval_summary.csv`, `e1_alpha.csv`, `e1_samples.png`, `e1_samples.pdf` | `python experiments/e1_samples.py` |
| `eval/expert.csv` and its row in `eval_summary.csv` | `python evaluate.py --controller expert` |
| `e1_samples.png`, `e1_samples.pdf` with the expert line | `python experiments/e1_samples.py --plot-only` (after the expert run) |
| `replay/expert_10032.gif`, `replay/expert_10032_last10.png` | `python evaluate.py --controller expert --replay 10032` |
| `replay/expert_10097.gif`, `replay/expert_10097_last10.png` | `python evaluate.py --controller expert --replay 10097` |
| `replay/alpha_N256_10032.gif`, `replay/alpha_N256_10032_last10.png` | `python evaluate.py --replay 10032` |
| `replay/alpha_N256_10097.gif`, `replay/alpha_N256_10097_last10.png` | `python evaluate.py --replay 10097` |
| `eval/beta.csv` and its row in `eval_summary.csv` | `python evaluate.py --controller beta` |
| `eval/bc.csv` and its row in `eval_summary.csv` | `python evaluate.py --controller bc` |
| `replay/<run>_10002.gif`, `replay/<run>_10002_last10.png` for run in {beta, bc, expert} | `python evaluate.py --controller <run> --replay 10002` |
| `replay/<run>_10000.gif`, `replay/<run>_10000_last10.png` for run in {beta, bc, expert} | `python evaluate.py --controller <run> --replay 10000` |
| `e1_split.csv` | `python experiments/e1_samples.py --split` |
| `eval/gamma_N<N>.csv` for N in {8, 16, 32, 64, 128, 256, 1024}, their rows in `eval_summary.csv`, `e1_gamma.csv`, `e1_paired.csv`, `e1_samples.png`, `e1_samples.pdf` with the gamma series and the beta line | `python experiments/e1_samples.py --controllers gamma` (after the alpha, expert and beta runs) |
| `eval/gamma_N256.csv` and its row in `eval_summary.csv` alone | `python evaluate.py --controller gamma --N 256` |
| `replay/gamma_N256_10002.gif`, `replay/gamma_N256_10002_last10.png` | `python evaluate.py --controller gamma --N 256 --replay 10002` |
| `replay/gamma_N256_10000.gif`, `replay/gamma_N256_10000_last10.png` | `python evaluate.py --controller gamma --N 256 --replay 10000` |
| `replay/gamma_N8_10011.gif`, `replay/gamma_N8_10011_last10.png` | `python evaluate.py --controller gamma --N 8 --replay 10011` |
| `replay/alpha_N8_10011.gif`, `replay/alpha_N8_10011_last10.png` | `python evaluate.py --N 8 --replay 10011` |
| `e2_scenes.png`, `e2_scenes.pdf` | `python env.py --ood` (needs `data/demos.npz`) |
| `e2/<condition>_<controller>.csv` for condition in {many, large, rotated} and controller in {alpha, gamma, beta, expert}, `e2_ood.csv`, `e2_ood.png`, `e2_ood.pdf` | `python experiments/e2_ood.py` (after the test-set runs alpha_N64, gamma_N64, beta and expert) |
| `e2_ood.csv`, `e2_ood.png`, `e2_ood.pdf` from the CSVs on disk | `python experiments/e2_ood.py --plot-only` |
| `e2/replay/<condition>_beta_10000.gif`, `e2/replay/<condition>_gamma_10000.gif` and their `_last10.png` for condition in {many, large, rotated}; `e2/replay/rotated_gamma_10032.gif`, `e2/replay/rotated_alpha_10032.gif` and their `_last10.png` | `python experiments/e2_ood.py --gifs` (after `python experiments/e2_ood.py`) |
| `e3/<controller>_lam<lambda>.csv` for controller in {alpha, gamma} and lambda in {0.01, 0.1, 1, 10, 100}, `e3/refine1_lam1.csv`, `e3/refine2_lam1.csv`, `e3_modes.csv`, `e3_lambda.png`, `e3_lambda.pdf`, `e3_averaging.png`, `e3_averaging.pdf` | `python experiments/e3_modes.py` (after `python flow_policy.py`) |
| `e3_modes.csv`, `e3_lambda.png`, `e3_lambda.pdf`, `e3_averaging.png`, `e3_averaging.pdf` from the CSVs on disk | `python experiments/e3_modes.py --plot-only` |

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
