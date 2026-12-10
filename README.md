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

- `alpha`: `make_alpha(N=256, seed=0)`, Gaussian MPPI with the locked settings, only N and the seed changed.
- `expert`: `make_expert(seed=0)`, the same MPPI with N = 2048 and 3 updates per step.
- `beta`: `make_beta(seed=0)`, the flow policy of `checkpoints/flow.pt` used directly as a controller.
- `bc`: `make_bc(seed=0)`, the BC baseline of `checkpoints/bc_mse.pt`.

`beta` and `bc` are `PolicyController(policy, seed)` objects. At every control step `act(state)` encodes the observation, takes one chunk with `policy.chunks(obs, 1, gen)` and executes only its first action (the action horizon is 1: the policy plans 16 steps and replans at every step). Each controller owns a `torch.Generator` seeded with its seed, so an episode depends only on the scene and the seed. BC is deterministic, so its seed changes nothing. `get_policy(path)` loads a checkpoint as a `FlowPolicy` or `BCPolicy` according to its kind and caches it, so each file is read once per process.

- Runs alpha (N = 256, seed 0) on scene 0 twice, each time with a fresh controller, then the expert once, then beta twice with seed 0, beta once with seed 1 and BC once. Prints outcome, steps, mean ESS ("-" for the policies, which have none) and milliseconds per control step for each run, and whether the two alpha and the two beta trajectories are identical (they are: same scene, same seed).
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

- `--controller {alpha, bc, beta, expert}`: the controller (default `alpha`).
- `--N 256`: samples per update, alpha only (default 256).
- `--seeds {test, tune}`: the 200 test scenes or the 20 tuning scenes (default `test`).
- `--n-scenes 200`: evaluate on the first n scenes of the set (default all).
- `--replay SEED`: rerun the single episode on scene SEED exactly as in the evaluation, print it step by step and save it as a GIF, instead of evaluating.

The run is named `alpha_N<N>`, `expert`, `beta` or `bc`, with the suffix `_tune` on the tuning scenes (e.g. `expert_tune`), so a tuning run never replaces a test-set result.

- Prints a summary: success, collision and timeout rates; a 95% Wilson interval for the success rate; mean cost and mean steps of successful episodes with their standard errors; mean ESS (nan for the policies); milliseconds per control step (total time over total steps); and the wall-clock time. It then prints the collisions grouped by hit (wall, obstacle 0, obstacle 1, ...), each with its count and the median step at which it happens. For the expert it also prints the data-collection estimate: 1000 training episodes x mean steps x milliseconds per step, in minutes, and the expected number of (observation, chunk) pairs.
- The episode cost is the shared step cost summed over the executed path, pairing each input u_t with the state x_{t+1} it produces. Cost and steps are averaged over successful episodes only, so compare success rates first: a controller that fails on hard scenes is averaged over easier ones.
- Saves:
  - `results/eval/<run>.csv`: one row per episode with controller, parameters (e.g. `N`), scene seed, outcome, hit, steps, episode cost, mean ESS (empty for controllers without ESS) and milliseconds per control step.

The hit column says what a collision hit, read from the final position of the episode (the first state in collision, checked without the cost margin): the index of the obstacle whose edge it is inside, or `wall` if it left the world. It is empty for a success or a timeout. The index is the obstacle's row in `scene.obstacles`; obstacle 0 is always the blocker on the start-goal line, while 1-4 are the other obstacles in placement order and have no fixed meaning across scenes. CSVs written before the column existed have no hit column until the run is repeated.
  - `results/eval_summary.csv`: one row per run with the summary above. Rerunning a run replaces its own row; the rows of other runs are kept.

With `--replay SEED`:

- Prints one line per step: speed, distance to the nearest obstacle edge (negative inside), distance to the nearest wall, the control and, for MPPI, the ESS of the plan made at that state; then the outcome and, for a collision, the hit.
- Saves:
  - `results/replay/<run>_<SEED>.gif`: the episode in real time. MPPI frames are drawn like `results/mppi_episode.gif`. Policy frames show the executed chunk rolled out from the current state and a text box with the step and the chunk's first action; for beta they also show 16 more chunks sampled from the same observation. These come from a separate generator and are drawn after the episode, so the replayed episode is the same as in the evaluation.
  - `results/replay/<run>_<SEED>_last10.png`: the last 9 control steps and the outcome frame side by side.

The expert collides in test scenes 10032 and 10097 because it approaches the wall faster than it can brake within its 1.6 s horizon; failed expert episodes are dropped from the demonstrations.

Used directly as controllers, both policies fail on most test scenes: beta succeeds in 13.5% and BC in 23.0%, against 100% for alpha and 99% for the expert. Nearly all failures are collisions with an obstacle around steps 14-21, at about 3.6 m/s; about half are with the blocker and half with another obstacle, and only BC hits the wall (4 times). Both policies do as badly on training scenes, so this is not a test-set effect: small action errors move the state away from the expert's states, where the policy is worse (the compounding error of Ross et al. 2011). The replays of scenes 10002 and 10000 show the two failure types. In 10002 beta takes the expert's route but descends too slowly and reaches the blocker too high; from step 8 every sampled chunk collides, while the expert could still plan around it until step 13. In 10000 both policies take a route through obstacle 3 that the expert drops after two steps; beta's sampled chunks collide from step 2. In both cases the colliding chunks are visible many steps before the impact, which is what the MPPI cost can filter.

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
