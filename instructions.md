# Instructions

This is the full reference for running every script and reproducing every result; the project overview is in [README.md](README.md), and the papers cited here are listed in its [References](README.md#references).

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

Every command of the table in [Files in `results/`](#files-in-results) and a few checks that save nothing, in dependency order: each command comes after everything it reads (`data/demos.npz`, the checkpoints, earlier CSV files). Run them from the repository root with the virtual environment active. The commands are the same on Ubuntu and Windows. The lines starting with `#` are comments: bash and PowerShell ignore them; in the Windows command prompt (cmd) skip them.

```bash
# No data needed
python env.py
python env_unicycle.py
python env_unicycle.py --expert
python cost.py
python mppi.py
python mppi.py --sweep --seeds 0 1 2
python mppi.py --sweep --lambda 1.0 --seeds 0 1 2
python mppi.py --lambda-seeds
python obs.py
python collect_data.py --symmetric
python collect_data.py --check
python collect_data.py --env unicycle --check
python flow_policy.py --toy
python evaluate.py --seeds tune
python evaluate.py --controller expert --seeds tune
# Demonstrations
python collect_data.py
python collect_data.py --inspect
python collect_data.py --env unicycle
# Policies
python flow_policy.py
python flow_policy.py --check-chunks
python flow_policy.py --env unicycle
python env_unicycle.py --chunks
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
# E4 (close every other application before the first line)
python experiments/e4_timing.py
python experiments/e4_timing.py --spread
python experiments/e4_timing.py --euler
python evaluate.py --controller alpha --N 2048
python evaluate.py --controller alpha --N 4096
python evaluate.py --controller alpha --N 8192
python experiments/e4_timing.py --report
# E5
python experiments/e5_dial.py --tune
python experiments/e5_dial.py
python experiments/e5_dial.py --plot-only
python experiments/e5_dial.py --gifs
python experiments/e5_dial.py --modes
# E6 (close every other application before the second line)
python experiments/e6_unicycle.py
python experiments/e6_unicycle.py --timing
python experiments/e6_unicycle.py --plot-only
python experiments/e6_unicycle.py --gifs
python experiments/e6_sample_cost.py
python experiments/e6_unicycle.py --plain
# Check of the code against the stored CSV files
python evaluate.py --regression
```

The long steps on the reference machine (AMD Ryzen 5 5500U, CPU only): `python collect_data.py` about 7.8 minutes and `--env unicycle` roughly 20 minutes (estimated from single episodes), `python env_unicycle.py --expert` about 1.5 minutes, `python flow_policy.py` about 1.9 minutes, the same with `--env unicycle`, `python bc_mse.py` about 2.0 minutes, `python experiments/e1_samples.py` about 2 minutes for alpha and `--controllers gamma` about 6 minutes, `python experiments/e1_samples.py --split` about 1 minute, `python experiments/e2_ood.py` about 9 minutes, `python experiments/e4_timing.py` about 4 minutes and `--euler` about 2.7 minutes, `python experiments/e5_dial.py --tune` about 1.5 minutes and `--modes` about 1 minute, `python experiments/e6_unicycle.py` roughly 30 minutes (estimated; 9 minutes as five `--only` processes in parallel with one thread each) `--timing` about 4.3 minutes, `--gifs` about 2.3 minutes and `--plain` roughly 7 minutes (estimated; 3 minutes as four processes), `python env.py --ood` about 33 s and `python flow_policy.py --toy` about 14 s. The `--plot-only` lines only redraw from the CSV files; `python experiments/e1_samples.py --plot-only` and `python evaluate.py --controller gamma --N 256` repeat results that later or earlier lines also write, and give the same files.

Every run is seeded: scenes by their seed, controllers by the scene seed (E3: by `E3_SEEDS`), and data splits, network weights, training noise and sampled chunks by fixed generator seeds. On the same machine and PyTorch build the commands reproduce the same numbers, except the milliseconds per control step; other hardware can differ in the last floating-point digits.

## Scene seeds

A scene is fully determined by its seed, and every seed range has one purpose. The ranges are defined once in `env.py` (`FIGURE_SEEDS`, `TUNE_SEEDS`, `TEST_SEEDS`, `TRAIN_SEEDS`, `E3_SEEDS`, `E6_TEST_SEEDS`, `E6_TRAIN_SEEDS`, `E6_TUNE_SEEDS`), and importing `env` raises an error if any two of them overlap.

- 0-4: figures and GIFs.
- 1000-1019: tuning of lambda and sigma.
- 10000-10199: the test set (200 scenes). Results are reported on it, and no parameter is ever tuned on it.
- 20000-20999: training demonstrations (1000 expert episodes).
- 30000-30209 (`E3_SEEDS`): controller seeds of the 210 E3 episodes only. The E3 scenes are not drawn from these seeds; they are copies of `symmetric_scene(offset)` that carry the seed so that each episode has its own controller seed.
- 40000-40199 (`E6_TEST_SEEDS`), 50000-50999 (`E6_TRAIN_SEEDS`) and 60000-60049 (`E6_TUNE_SEEDS`): test, training and tuning scenes of the unicycle (`make_gap_scene`).

When a controller is evaluated, every episode gets a fresh controller whose random seed equals the scene seed. Each episode is therefore independent of the others and can be replayed exactly on its own.

## How to run

Activate the virtual environment first (`source .venv/bin/activate` on Ubuntu, `.venv\Scripts\activate` on Windows), then run each script from the repository root. The commands are the same on both systems. Figures are written to `results/`, which is created if missing.

### `python env.py`

Environment, dynamics and the obstacle-blind PD baseline.

- Prints a dynamics check: a constant input u = (1, 0) for 10 steps from rest must give p_x = 0.5 m and v_x = 1 m/s (exact zero-order-hold discretization, so the error is float32 rounding only).
- Prints the outcome of the PD baseline (`success`, `collision` or `timeout`) for seeds 0-4. The PD controller drives straight at the goal, so it collides with the obstacle that every scene places on the start-goal line.
- `run_episode(controller, scene)`, which every script uses for closed-loop runs, returns the trajectory, the inputs, the outcome, the number of steps, the mean ESS, `ms` (the list of `act()` times in milliseconds, one per step) and `ms_per_step` (its mean).
- The robot is a `Robot(name, step, u_max, max_steps, speed)`: the dynamics `step([N, 4], [N, 2]) -> [N, 4]`, the limit of each input, the episode length and the speed in m/s of a state [4]. `scene.robot` gives it (`DOUBLE_INTEGRATOR`, or `UNICYCLE` for the gap scenes of `env_unicycle.py`), `scene.initial_state()` the first state [4] (at rest at the start for the double integrator), and `scene.dist` the distance to the goal used by the cost: None for the straight line, or a function of positions [..., 2] that returns [...] in m, and the goal term is then W_G dist(p)^2. `run_episode`, the MPPI controllers and the GIFs take the dynamics and the limits from there; `rollout(x0, U, step_fn=step)` uses the double integrator unless another step is given.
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

### `python env_unicycle.py`

A second robot and its scenes: a unicycle that cannot stop, and a wall with one or two narrow gaps between start and goal. A few seconds.

- `unicycle_step(x, u)`: state (px, py, theta, v), input (a, omega) with |a| <= 2 m/s^2 and |omega| <= 1 rad/s, speed limited to 1-2 m/s. v' = clamp(v + a dt), theta' = theta + omega dt, and the position moves by (v + v') / 2 dt along the heading at mid-step, theta + omega dt / 2. `UNICYCLE` is the `Robot` with these limits and 200 steps per episode.
- `make_gap_scene(seed)` returns a `GapScene`: a `Scene` with the initial heading `theta0`, the gaps `(x, y, width)` and the wall's `axis` (0 vertical, 1 horizontal). The robot starts at 1 m/s along `theta0`. The scene depends only on its seed. It is drawn with a vertical wall and the start on its left:
  - wall at x in [4, 6] m; 1 or 2 gaps with centers in [1, 9] m, at least 3 m apart, 0.6-0.8 m wide between the round ends of the wall (a pair of centers that is too close is drawn again, so one and two gaps stay equally likely);
  - the wall runs from -0.4 to 10.4 m; each segment between the gaps is one solid bar, 0.8 m thick with round ends of radius 0.4 m that touch the ends of the segment;
  - start in [0.7, 2.0] x [1, 9] m, goal in [8.0, 9.3] x [1, 9] m;
  - 2 or 3 extra circles of radius 0.4-0.8 m, fully inside the world (0.2 m from the border, as in `make_scene`), with their edge at least 0.6 m from start and goal, 1.0 m from the wall and 0.9 m from each other;
  - then mirrored left-right and x and y swapped, each with probability 1/2; `theta0` is the direction to the goal plus up to +-0.5 rad.
- `scene.obstacles` has rows (cx, cy, r, hx, hy): a core box with half sizes hx, hy around the center, grown by r on every side. A wall segment has r = 0.4 and its half length minus 0.4 along the wall, a circle hx = hy = 0. A point is inside where the distance to the core box is below r (plus the safety margin in the cost). The wall segments come first, then the extra circles, so obstacle 0 is not a blocker on the start-goal line as in `make_scene`; `hit` = `wall` still means the world border. The scenes of `make_scene` keep their rows (cx, cy, r).
- `DistanceMap(scene)`: the length of the shortest path to the goal on a grid of 0.1 m, around the obstacles grown by the cost's safety margin (Dijkstra from the grid point nearest the goal, 8 neighbors). Blocked points then get their smallest neighbor plus the step length, layer by layer, so every value is finite. `map(p)` interpolates bilinearly at positions [..., 2] (clamped to the world), `map.descent(p)` is the unit vector of minus the gradient, `map.connected` says whether a path leads from the start to the goal. With 8 directions the lengths are up to 8% too long, which gives the level sets their corners. The map knows positions only: no heading, speed or turning radius.
- `scene.dist` is this map, built once per scene (about 20 ms), so the cost uses W_G dist(p)^2 with the path length. With `use_map=False` (`dataclasses.replace(scene, use_map=False)`) it is None and the cost uses the straight-line distance. `make_gap_scene` draws the scene again if the map does not connect the start to the goal; none of the seeds checked (all test and tuning seeds, every fifth training seed) needed it.
- For these scenes `encode_obs` returns the unicycle observation, which describes a wall segment by its nearest point (see `python obs.py`).
- `rotate_gap_scene(scene)`: the scene and the initial heading turned by 90 degrees counter-clockwise, as `rotate_scene`; hx and hy swap.
- Prints the dynamics checks: 10 steps at full acceleration from 1 m/s (1.75 m, 2 m/s) and 63 steps at 1 rad/s and 1 m/s, which end 0.017 m from the starting point because 63 steps turn 6.3 rad instead of 2 pi.
- Prints the number of test scenes with two gaps (96 of 200), the range of the obstacle count (4-6) and of the gap widths (0.602-0.799 m), a wall check, and the outcome of alpha (N = 64, controller seed = scene seed) on seeds 40000-40003.
- The wall check looks up `in_collision` every 0.01 m along the wall's center line: it must be true exactly outside the gaps (0 points differ), and the width of every opening must match the stored one (largest error 0.0097 m, below the step).
- Saves:
  - `results/e6_scenes.png`: seeds 40000-40003 with the level sets of the distance map (every 1 m), the initial heading (arrow) and alpha's trajectory on the map cost.

### `python env_unicycle.py --expert`

Alpha with N = 8, 16, 64 and 256 (`EXPERT_NS`) and the expert (N = 2048, 3 iterations) on the 50 tuning scenes (`E6_TUNE_SEEDS`) with the map cost, through `evaluate()`. About 1.5 minutes on the reference machine.

- Prints per run the successes, collisions, timeouts, the mean cost of successes and the milliseconds per step, then for every timeout the smallest straight-line distance to the goal during the episode. For that it runs the timed-out episodes once more, which gives the same episodes.
- Saves nothing.

| Run | Success | Collision | Timeout | Mean cost |
|---|---|---|---|---|
| alpha N = 8 | 30 | 19 | 1 | 1872.5 |
| alpha N = 16 | 40 | 6 | 4 | 2150.2 |
| alpha N = 64 | 46 | 0 | 4 | 2019.2 |
| alpha N = 256 | 48 | 0 | 2 | 2012.9 |
| expert | 50 | 0 | 0 | 2044.4 |

The mean costs are over different sets of successes, so they do not rank the runs.

### `python env_unicycle.py --chunks`

The unicycle's policy chunks against Gaussian samples, from the start state of the test scenes with two gaps. Needs `checkpoints/flow_unicycle.pt`. A few seconds.

- In each scene it draws 50 chunks (`CHUNKS_N`) and 50 Gaussian samples (sigma = 1 around a zero plan, clamped to the input limits, as MPPI's first update) and rolls them out over the 16 steps. A rollout heads for the gap nearest to its end point.
- Prints the share of the 50 chunks that head for the more popular gap: mean 95.0% over the 96 scenes, and all 50 agree in 67. The rollouts cover at most 2.95 m, so the nearest gap also depends on the start position.
- Saves:
  - `results/e6_gap_chunks.png`: both bundles in the first two of these scenes (40003 and 40004), over the obstacles and the level sets of the distance map.

### `python cost.py`

Shared trajectory cost and a timing benchmark.

The step cost is w_g ||p - g||^2 + w_u ||u||^2 + 1000 per colliding step, with w_g = 1 and w_u = 0.1. Inside the cost, a point counts as colliding when it lies within 0.15 m (the safety margin) of an obstacle, or outside the world. The real collision check that decides success or failure uses no margin: only a point inside an obstacle or outside the world collides. The trajectory cost pairs each input u_t with the state x_{t+1} it produces and sums over the horizon.

- Prints the cost and the number of colliding steps (with the margin and without) of three hand-made input sequences on scene 0: zero input (942.79, 0 colliding steps), full acceleration towards the goal (743.90, 0) and full acceleration into the left wall (7195.10, 6).
- Times one batched rollout plus cost for N = 256, 1000 and 2048 random input sequences (mean and standard deviation over 50 calls) and estimates the time per control step of the expert MPPI (2048 samples x 3 iterations).
- Saves:
  - `results/random_rollouts.png`: 50 random rollouts from the start of scene 0, colored by trajectory cost (dark = cheap).

### `python mppi.py`

Gaussian MPPI (Williams et al. 2018) with the locked settings: N = 256 samples, horizon H = 16, temperature lambda = 1, noise standard deviation sigma = 1 m/s^2, one update per control step, warm start by shifting the plan. Samples are clamped to the control limits and the plan is updated with the noise that was actually applied, so the plan always stays feasible. The expert used for demonstrations is the same controller with N = 2048 and 3 updates per step.

Every MPPI controller has an attribute `profile` (default False) and a dictionary `phase_s = {"policy": 0.0, "rollout": 0.0}`, which `reset` zeroes. With `profile = True`, each update adds the seconds of `rollout` plus `trajectory_cost` to "rollout"; gamma also adds those of `encode_obs` plus `chunks` to "policy", and `PolicyController` fills only "policy". It changes no random draw and no result; only `experiments/e4_timing.py` turns it on.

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

#### Unicycle observation

The unicycle has its own observation, `encode_unicycle(state, scene)`; `encode_obs` calls it when the scene's robot is the unicycle, so the controllers and the recorder use one function for both robots. It returns `UNICYCLE_OBS_DIM = 17` float32 numbers (names in `UNICYCLE_OBS_NAMES`), all vectors in the robot frame (x forward, y left):

- `v`: the speed;
- `gx, gy`: goal minus p;
- `dx, dy`: the descent direction of the distance map at p, a unit vector; it always comes from the map, also when the cost uses the straight-line distance (`use_map=False`);
- `o1x, o1y, o1r, ..., o4r`: the 4 nearest obstacles by edge distance, nearest first, as (nearest point of the core box minus p, r); for a circle the core is its center.

It contains no position, no heading and no distance to the world border. The script also prints this observation for scene 40000 at its start and for the same scene turned by 90 degrees; the largest difference is 0.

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

- `--env {double_integrator, unicycle}`: the robot and its training scenes (default `double_integrator`, seeds 20000-20999; `unicycle`: gap scenes, seeds 50000-50999). `--symmetric` and `--inspect` accept only the double integrator.
- `--episodes 1000`: number of training seeds, from the first one on.
- `--out`: file name under `data/`, default `demos.npz`, or `demos_unicycle.npz` for the unicycle (`data/` is created if missing; `data/` is not tracked by git).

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

### `python collect_data.py --env unicycle`

The same collection for the unicycle: the expert on the gap scenes of seeds 50000-50999 (`E6_TRAIN_SEEDS`), successes only, saved to `data/demos_unicycle.npz` (not in the repository). An episode takes about 1 s on the reference machine, so all 1000 take roughly 20 minutes. It keeps 989 of the 1000 episodes (48520 pairs, 49.1 steps on average, 8.8 MB); in the 471 kept scenes with two gaps the expert takes gap 0 in 235 and gap 1 in 236. The 11 dropped episodes are 9 timeouts (seeds 50004, 50069, 50149, 50207, 50227, 50239, 50414, 50612, 50954) and 2 collisions in the first 7 steps (50174, 50454). In 7 of the timeouts the robot passes the wall but misses the goal by 0.31-0.50 m and circles it. `--episodes` and `--out` work as above.

The file has the fields of `data/demos.npz` with these differences: `obs`, `obs_mean` and `obs_std` have 17 numbers; `act` is (a, omega) in m/s^2 and rad/s; `state` is (px, py, theta, v); `act_scale` is [2.0, 1.0], one limit per input; and `side` is replaced by `gap` ([E] int32), the index in `scene.gaps` of the gap where the path crosses the wall's center line for the last time.

With `--check` it records seeds 50000-50002 as `python collect_data.py --check` does and saves no data: `obs` is [T, 17], and the index of the gap passed is printed instead of the passing side.

- Saves:
  - `results/demo_chunks_unicycle.png` (with `--check`): the executed path of seed 50000, its initial heading and every 8th stored plan.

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

- `load_demos(path)`: observations z-scored with the stored `obs_mean` and `obs_std` [M, 18]; actions divided by `act_scale` (one number, or one per input) and flattened row by row [M, 32] (u0x, u0y, u1x, u1y, ...).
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

- `--env {double_integrator, unicycle}`: the robot (default `double_integrator`); see below. Only the training and `--plot-only` accept `unicycle`.
- `--plot-only`: redraw `results/fm_training.png` from `checkpoints/flow.pt` without training. Panel (b) is recomputed from the saved weights and the held-out episodes of `data/demos.npz`, and gives the same numbers.

### `python flow_policy.py --env unicycle`

The same network and training on `data/demos_unicycle.npz` (run `python collect_data.py --env unicycle` first). The input size comes from the data: 17 observation numbers instead of 18, so `VelocityNet(17, 32)`. 49 of the 989 episodes (2626 pairs) are held out. Best epoch 194, validation loss 0.248 (0.08 in the first tau bin, 0.72 in the last); about 1.9 minutes.

- Saves:
  - `checkpoints/flow_unicycle.pt` (`UNICYCLE_CHECKPOINT`, not in the repository): the same keys as `checkpoints/flow.pt`, with `act_scale` = [2.0, 1.0]. The controllers use it with `ckpt=UNICYCLE_CHECKPOINT`.
  - `results/fm_training_unicycle.png`: the two panels of `results/fm_training.png`.

### `python flow_policy.py --check-chunks`

Offline check of the trained policy against the expert, without running any episode. The check is `check_chunks(policy, fig_name)` and works with any policy that has `chunks()`; `python bc_mse.py --check-chunks` runs the same check on the BC baseline. `load_policy(path)` builds a `FlowPolicy` from `checkpoints/flow.pt`. Its `chunks(obs, n, gen, n_steps=EULER_STEPS)` takes one raw observation [18], normalizes it, samples n chunks with `n_steps` Euler steps (default 10), clips them to [-1, 1], multiplies by `act_scale` (one number or one per input; stored as a tensor in new checkpoints, as a float in older ones, and both load) and returns [n, 16, 2] in m/s^2.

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
- `beta`: `make_beta(seed=0, n_euler=EULER_STEPS, ckpt=FLOW_CHECKPOINT)`, the flow policy of `checkpoints/flow.pt` used directly as a controller; `n_euler` is the number of Euler steps per chunk (default 10) and `ckpt` the checkpoint file.
- `bc`: `make_bc(seed=0)`, the BC baseline of `checkpoints/bc_mse.pt`.
- `gamma`: `make_gamma(N=256, seed=0, frac=POLICY_FRACTION, lam=1.0, n_euler=EULER_STEPS, ckpt=FLOW_CHECKPOINT)`, guided MPPI with K = round(frac * N) of its N samples from the flow policy; `lam` as for alpha, `n_euler` and `ckpt` as for beta.
- `dial` (delta): `make_dial(N=256, seed=0, n_anneal=2, beta1=2.0, beta2=2.0)`, annealed Gaussian MPPI: the same N rollouts in total, split over `n_anneal` updates with decreasing noise.
- `dial_gamma` (epsilon): `make_dial_gamma(...)`, the same arguments plus `frac=POLICY_FRACTION` and `ckpt=FLOW_CHECKPOINT`: delta with round(frac * N / n_anneal) policy chunks in the first update.

`beta` and `bc` are `PolicyController(policy, seed, n_euler)` objects (`n_euler` is ignored for BC). At every control step `act(state)` encodes the observation, takes one chunk with `policy.chunks(obs, 1, gen)` and executes only its first action (the action horizon is 1: the policy plans 16 steps and replans at every step). Each controller owns a `torch.Generator` seeded with its seed, so an episode depends only on the scene and the seed. BC is deterministic, so its seed changes nothing. `get_policy(path)` loads a checkpoint as a `FlowPolicy` or `BCPolicy` according to its kind and caches it, so each file is read once per process.

`gamma` is a `GuidedMPPI(cfg, policy, n_policy, device="cpu", n_euler=EULER_STEPS)`, a subclass of the MPPI controller that changes only where the samples of one update come from. With `POLICY_FRACTION = 0.5` and N = 256, each update uses:

- K = N/2 = 128 policy chunks, `policy.chunks(obs, K, gen)` from the current observation, drawn with the controller's own generator;
- N - K = 128 Gaussian samples around the previous (warm-started) plan U, clamped to the control limits, exactly as in alpha.

The rest of the update is alpha's, unchanged: each sample's cost S_k, weights w_k proportional to exp(-S_k / lambda), and U <- U + sum_k w_k (V_k - U), which equals the weighted average sum_k w_k V_k of the sampled sequences. The weights need no density of the flow policy, because the base distribution of the update is taken to be the sampling distribution itself, as with alpha = 1 in Williams et al. 2018, Sec. III-D2, here extended to the policy-Gaussian mixture. A policy chunk that hits an obstacle pays the collision penalty and gets practically zero weight, so the cost filters the policy's mistakes. Besides MPPI's `X`, `S`, `w` and `ess`, the debug of each update holds `n_policy` (K), `w_policy` (the total weight of the K policy samples) and `best_policy` (1 if the cheapest sample is a policy sample); the properties `mean_w_policy` and `mean_best_policy` give their means over the episode. With `n_policy = 0` no policy call is made and the Gaussian draw is the same as alpha's, so the controller reproduces alpha bit for bit. Guided MPPI runs on the CPU, like the flow policy. Internally, `_sample(x)` draws the N sequences (the K chunks first, then the Gaussian ones) `_score(x, V)` computes the rollouts, costs, weights and debug values, and `_policy_stats(S, w)` the policy entries and their running sums, so subclasses can reuse them. `_sample` also takes the number of samples, the number of chunks and sigma; the defaults are gamma's.

`make_gamma_refine(N=256, seed=0, n_refine=2, lam=1.0, frac=POLICY_FRACTION)` builds a `RefinedGuidedMPPI(cfg, policy, n_policy, n_refine)`, the "pick and refine" variant used in E3 (not in `CONTROLLERS`). Each update draws and scores the same N samples as gamma (same debug values and `w_policy` sums), but instead of averaging them it keeps only the cheapest, U = V[argmin S], the coarse-to-fine idea of Xue et al. 2024 (Sec. III-B). It then runs `n_refine` Gaussian MPPI iterations around U, each with N new samples from the controller's generator: V2 = clamp(U + sigma eps), weights w2 proportional to exp(-S2 / lambda), U <- U + sum_k w2_k (V2_k - U). One control step therefore costs N (1 + n_refine) rollouts and the same K policy chunks as gamma.

`dial` and `dial_gamma` are `AnnealedMPPI(cfg, n_anneal, beta1, beta2, policy=None, n_policy=0)` objects. `cfg.N` is the total number of rollouts per control step: with I = `n_anneal`, each iteration gets N // I, and the remainder goes one each to the first iterations. With N = 256 and I = 2 these are 128 + 128 rollouts, and dial_gamma draws round(0.5 * 256 / 2) = 64 policy chunks and 64 Gaussian samples in the first iteration and 128 Gaussian samples in the second, so half as many chunks as gamma. `annealed_sigma(cfg, n_anneal, beta1, beta2)` gives the noise standard deviation of iteration i = I, ..., 1 at horizon step h = 1, ..., H (Xue et al. 2024, eq. 7): sigma exp(0.5 (-(I - i) / (beta1 I) - (H - h) / (beta2 H))). The first iteration (i = I) has the most noise and the first action (h = 1) the least; `math.inf` for a beta switches that decay off. With the defaults (I = 2, both betas 2, sigma = 1) the first and last action get 0.791 and 1.000 in the first iteration and 0.698 and 0.882 in the second. Each iteration draws Gaussian samples around the current plan and applies the MPPI update, and the next one starts from the new plan; the policy chunks are drawn only in the first. The debug holds `X`, `S`, `w` and `ess` of the last iteration, so the ESS is out of about N / I samples, and `n_anneal`; `n_policy`, `w_policy` and `best_policy` come from the first iteration and exist only with a policy (`mean_w_policy` is None for delta). With `n_anneal = 1` and both betas infinite it reproduces alpha, or gamma with a policy, bit for bit. A ValueError is raised unless 1 <= `n_anneal` <= N, `cfg.n_iters` is 1 and the policy chunks fit in the first iteration.

`POLICY_FRACTION = 0.5` was checked on the tuning scenes with `python experiments/e1_samples.py --split`: 0.25 and 0.5 tie on successes (57 of 60), 0.25 is cheaper by less than one standard error, and 0.5 was kept.

- Runs alpha (N = 256, seed 0) on scene 0 twice, each time with a fresh controller, then the expert once, then beta twice with seed 0, beta once with seed 1 and BC once. Then gamma (N = 256) twice with seed 0 and once with seed 1, and guided MPPI with `n_policy = 0` against alpha (N = 256, seed 0). Prints outcome, steps, mean ESS ("-" for the policies, which have none) and milliseconds per control step for each run, for gamma also the episode means of `w_policy` and `best_policy`, and whether the repeated alpha, beta and gamma trajectories are identical (they are: same scene, same seed) and whether the `n_policy = 0` run is identical to alpha (it is).
- Then `AnnealedMPPI` with one iteration and no decay against alpha and, with 128 policy chunks, against gamma (both identical), one run of dial and dial_gamma (N = 256, 2 iterations; success after 54 and 32 steps), and the sigma of the first and last action in every iteration for I = 2 and I = 4.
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

- `--controller {alpha, bc, beta, dial, dial_gamma, expert, gamma}`: the controller (default `alpha`).
- `--N 256`: samples per control step, alpha, gamma, dial and dial_gamma only (default 256); an error for the other controllers.
- `--anneal 2`: annealing iterations (`n_anneal`), dial and dial_gamma only (default 2); an error for the other controllers. `--N` stays the total over the iterations, e.g. `python evaluate.py --controller dial --N 256 --anneal 4` runs 4 iterations of 64 samples and is saved as `dial_N256_I4`.
- `--seeds {test, tune}`: the 200 test scenes or the 20 tuning scenes (default `test`).
- `--n-scenes 200`: evaluate on the first n scenes of the set (default all).
- `--replay SEED`: rerun the single episode on scene SEED exactly as in the evaluation, print it step by step and save it as a GIF, instead of evaluating.
- `--regression`: check that the code still gives the stored results, instead of evaluating (see below). The other options are ignored.

The run is named `alpha_N<N>`, `gamma_N<N>`, `dial_N<N>_I<n_anneal>`, `dial_gamma_N<N>_I<n_anneal>`, `expert`, `beta` or `bc`, with the suffix `_tune` on the tuning scenes (e.g. `expert_tune`), so a tuning run never replaces a test-set result.

- Prints a summary: success, collision and timeout rates; a 95% Wilson interval for the success rate; mean cost and mean steps of successful episodes with their standard errors; mean ESS (nan for the policies); milliseconds per control step (total time over total steps); and the wall-clock time. It then prints the collisions grouped by hit (wall, obstacle 0, obstacle 1, ...), each with its count and the median step at which it happens, and, for gamma and dial_gamma, the mean of `w_policy` over the episodes. For the expert it also prints the data-collection estimate: 1000 training episodes x mean steps x milliseconds per step, in minutes, and the expected number of (observation, chunk) pairs.
- The episode cost is the shared step cost summed over the executed path, pairing each input u_t with the state x_{t+1} it produces. Cost and steps are averaged over successful episodes only, so compare success rates first: a controller that fails on hard scenes is averaged over easier ones.
- Saves:
  - `results/eval/<run>.csv`: one row per episode with controller, parameters (e.g. `N`), scene seed, outcome, hit, steps, episode cost, mean ESS (empty for controllers without ESS), `w_policy` (gamma and dial_gamma only: the mean over the episode's updates of the policy samples' total weight; empty for the other controllers) and milliseconds per control step. The summary row has no `w_policy`.

The hit column says what a collision hit, read from the final position of the episode (the first state in collision, checked without the cost margin): the index of the obstacle whose edge it is inside, or `wall` if it left the world. It is empty for a success or a timeout. The index is the obstacle's row in `scene.obstacles`; obstacle 0 is always the blocker on the start-goal line, while 1-4 are the other obstacles in placement order and have no fixed meaning across scenes. CSVs written before the column existed have no hit column until the run is repeated.
  - `results/eval_summary.csv`: one row per run with the summary above. Rerunning a run replaces its own row; the rows of other runs are kept.

With `--replay SEED`:

- Prints one line per step: speed, distance to the nearest obstacle edge (negative inside), distance to the nearest wall, the control and, for MPPI, the ESS of the plan made at that state (for gamma also `w_policy`); then the outcome and, for a collision, the hit.
- Saves:
  - `results/replay/<run>_<SEED>.gif`: the episode in real time. MPPI frames are drawn like `results/mppi_episode.gif`. Frames of dial and dial_gamma show the last iteration's samples, all Gaussian. Gamma frames draw the policy samples in green and the Gaussian samples in blue, up to 64 of each with the five heaviest of each group darker, and the text box adds the step's policy weight share. Policy frames show the executed chunk rolled out from the current state and a text box with the step and the chunk's first action; for beta they also show 16 more chunks sampled from the same observation (not for gamma, whose frames show its own samples). These come from a separate generator and are drawn after the episode, so the replayed episode is the same as in the evaluation.
  - `results/replay/<run>_<SEED>_last10.png`: the last 9 control steps and the outcome frame side by side.

With `--regression`:

- Reruns alpha (N = 64), gamma (N = 64), beta, the expert and dial (N = 64, 2 iterations) on the first 20 test scenes and compares every episode with its row in `results/eval/alpha_N64.csv`, `gamma_N64.csv`, `beta.csv`, `expert.csv` and `results/e5/dial_N64_I2.csv`, which must exist, together with `checkpoints/flow.pt`.
- Prints per run the number of episodes with the same outcome and number of steps, and the largest cost difference, with the new cost rounded to 4 decimals like the stored one. On the machine and PyTorch build that wrote the files, 20 of 20 and 0.0000 are expected.
- Saves nothing.

The expert collides in test scenes 10032 and 10097 because it approaches the wall faster than it can brake within its 1.6 s horizon; failed expert episodes are dropped from the demonstrations.

Used directly as controllers, both policies fail on most test scenes: beta succeeds in 13.5% and BC in 23.0%, against 100% for alpha and 99% for the expert. BC's successes cost 2568.9 +- 240.7 on average, over other scenes than beta's 2244.4 +- 267.8, and its step takes 0.24 ms (default threads). Nearly all failures are collisions with an obstacle around steps 14-21, at about 3.6 m/s; about half are with the blocker and half with another obstacle, and only BC hits the wall (4 times). Both policies do as badly on training scenes, so this is not a test-set effect: small action errors move the state away from the expert's states, where the policy is worse (the compounding error of Ross et al. 2011). The replays of scenes 10002 and 10000 show the two failure types. In 10002 beta takes the expert's route but descends too slowly and reaches the blocker too high; from step 8 every sampled chunk collides, while the expert could still plan around it until step 13. In 10000 both policies take a route through obstacle 3 that the expert drops after two steps; beta's sampled chunks collide from step 2. In both cases the colliding chunks are visible many steps before the impact, which is what the MPPI cost can filter.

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

Results: gamma is cheaper than alpha at every N (paired difference -154 at N = 8, -78 +- 7 at 256, -56 +- 4 at 1024, cheaper on 83-96% of the scenes) and matches the expert from N = 256 (+11.8 +- 8.0 at 256, -3.4 +- 5.4 at 1024). Its success rate equals alpha's from N = 32 on but is lower at N = 8 (90.5% against 96.0%). Each policy sample costs a 10-step Euler integration, so at equal N gamma is 2.6-4.8 times slower per step. E1 stops at N = 1024; the comparison at equal time, with alpha up to N = 8192 and one thread, is in E4 (`python experiments/e4_timing.py --report`).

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

### `python experiments/e4_timing.py`

Experiment E4: milliseconds per control step of alpha, beta, gamma and the expert (not BC), on the CPU with one thread. Needs `checkpoints/flow.pt` and an otherwise idle machine: close every other application. About 4 minutes on the reference machine.

- Controllers: alpha for N in `E1_NS` and 2048, 4096, 8192; gamma for N in `E1_NS`; beta; the expert; and with 1, 2 and 5 Euler steps beta and gamma at N = 64 and 256. All others use the default 10 Euler steps. Also dial (N = 64 and 256 with `n_anneal` 2 and 4, N = 1024 and 4096 with 4) and dial_gamma (N = 64 and 256 with 2).
- Scenes: the first 20 test scenes (`E4_SCENES`), 2 rounds (`E4_ROUNDS`). In each round and scene every controller runs one episode in turn, freshly built with the scene seed, so a slow drift of the machine affects all of them alike.
- What is timed: each call of `act()` (`ms` of `run_episode`). The first 5 steps of every episode (`WARMUP`) are left out of the median and the 95th percentile; the phase means use every step.
- Phases: with `controller.profile = True` a controller adds the seconds of each phase to `controller.phase_s`, which `reset` zeroes: "policy" is `encode_obs` plus `chunks`, "rollout" is `rollout` plus `trajectory_cost`. `profile` is False everywhere else.

Options:

- `--threads 1`: PyTorch threads (default 1). Times in the other result files use PyTorch's default thread count, so they are not directly comparable.
- `--quick`: one scene and one round; prints the table and saves nothing.
- `--spread`, `--euler`, `--report`: other parts of E4, described below; they time nothing.

Prints one table and the fit t = t0 + c N to alpha's medians (t0 in ms, c in microseconds per rollout), and one line if a CUDA GPU is available (it is not used).

Saves `results/e4_timing.csv`, one row per controller: `controller`, `N`, `n_euler` and `n_anneal` (empty where they do not apply), `median_ms` and `p95_ms` over the steps after the first 5 of each episode (`WARMUP`), `policy_ms`, `rollout_ms` and `other_ms` (means over all steps; other = total - policy - rollout), `n_steps` (all steps), `threads`, `cpu` and `torch`.

Times on the reference machine (I = `n_anneal`; ms per control step; policy, rollout + cost and other are means):

| Controller | N | Euler steps | I | Median | p95 | Policy | Rollout + cost | Other | Steps |
|---|---|---|---|---|---|---|---|---|---|
| alpha | 8 | - | - | 0.76 | 0.78 | 0.00 | 0.67 | 0.10 | 2268 |
| alpha | 16 | - | - | 0.78 | 0.79 | 0.00 | 0.68 | 0.10 | 2098 |
| alpha | 32 | - | - | 0.81 | 0.83 | 0.00 | 0.71 | 0.10 | 1960 |
| alpha | 64 | - | - | 0.87 | 0.89 | 0.00 | 0.77 | 0.11 | 1894 |
| alpha | 128 | - | - | 0.99 | 1.03 | 0.00 | 0.88 | 0.12 | 1802 |
| alpha | 256 | - | - | 1.23 | 1.29 | 0.00 | 1.10 | 0.14 | 1868 |
| alpha | 1024 | - | - | 2.73 | 2.99 | 0.00 | 2.45 | 0.31 | 1742 |
| alpha | 2048 | - | - | 4.76 | 5.33 | 0.00 | 4.34 | 0.54 | 1834 |
| alpha | 4096 | - | - | 8.84 | 9.95 | 0.00 | 8.27 | 0.88 | 1826 |
| alpha | 8192 | - | - | 21.05 | 26.03 | 0.00 | 19.15 | 1.78 | 1750 |
| gamma | 8 | 10 | - | 2.46 | 2.52 | 1.60 | 0.70 | 0.17 | 1782 |
| gamma | 16 | 10 | - | 2.65 | 2.70 | 1.77 | 0.72 | 0.17 | 1752 |
| gamma | 32 | 10 | - | 3.04 | 3.11 | 2.12 | 0.76 | 0.18 | 1852 |
| gamma | 64 | 10 | - | 3.78 | 3.85 | 2.79 | 0.81 | 0.18 | 1826 |
| gamma | 128 | 10 | - | 5.22 | 5.32 | 4.11 | 0.93 | 0.20 | 1810 |
| gamma | 256 | 10 | - | 8.21 | 8.38 | 6.84 | 1.16 | 0.22 | 1744 |
| gamma | 1024 | 10 | - | 27.10 | 27.71 | 23.97 | 2.53 | 0.37 | 1794 |
| beta | - | 10 | - | 1.19 | 1.22 | 1.19 | 0.00 | 0.01 | 912 |
| expert | 2048 | - | - | 14.22 | 15.85 | 0.00 | 13.06 | 1.49 | 1884 |
| beta | - | 1 | - | 0.26 | 0.28 | 0.26 | 0.00 | 0.01 | 832 |
| gamma | 64 | 1 | - | 1.48 | 1.52 | 0.50 | 0.81 | 0.17 | 1960 |
| gamma | 256 | 1 | - | 2.30 | 2.38 | 0.96 | 1.14 | 0.20 | 1764 |
| beta | - | 2 | - | 0.37 | 0.39 | 0.37 | 0.00 | 0.01 | 790 |
| gamma | 64 | 2 | - | 1.75 | 1.79 | 0.77 | 0.81 | 0.18 | 1898 |
| gamma | 256 | 2 | - | 2.98 | 3.07 | 1.63 | 1.15 | 0.21 | 1854 |
| beta | - | 5 | - | 0.68 | 0.71 | 0.68 | 0.00 | 0.01 | 940 |
| gamma | 64 | 5 | - | 2.51 | 2.57 | 1.52 | 0.81 | 0.18 | 1886 |
| gamma | 256 | 5 | - | 4.93 | 5.04 | 3.58 | 1.15 | 0.21 | 1752 |
| dial | 64 | - | 2 | 1.60 | 1.63 | 0.00 | 1.42 | 0.19 | 1860 |
| dial | 256 | - | 2 | 1.98 | 2.04 | 0.00 | 1.76 | 0.23 | 1920 |
| dial | 64 | - | 4 | 3.02 | 3.05 | 0.00 | 2.71 | 0.32 | 1864 |
| dial | 256 | - | 4 | 3.41 | 3.47 | 0.00 | 3.06 | 0.36 | 1864 |
| dial | 1024 | - | 4 | 4.85 | 5.07 | 0.00 | 4.36 | 0.52 | 1750 |
| dial | 4096 | - | 4 | 10.98 | 12.06 | 0.00 | 9.79 | 1.33 | 1776 |
| dial_gamma | 64 | 10 | 2 | 3.86 | 3.93 | 2.13 | 1.47 | 0.26 | 1772 |
| dial_gamma | 256 | 10 | 2 | 6.22 | 6.37 | 4.12 | 1.82 | 0.30 | 1790 |

Alpha's fit is t0 = 0.473 ms, c = 2.40 us per rollout. The largest N dominate it, so it is too low for small N: from N = 8 to 256 a rollout costs about 1.9 us on top of about 0.75 ms, which is why alpha's time hardly grows up to N = 64, and from N = 4096 to 8192 about 3.0 us. Rollouts and cost take 87-92% of alpha's step, the policy 65% (N = 8) to 89% (N = 1024) of gamma's with 10 Euler steps (74% at N = 64, 83% at N = 256). At equal N gamma takes 3.2 (N = 8) to 9.9 (N = 1024) times as long as alpha. One more Euler step costs about 0.10 ms for beta, 0.26 ms for gamma at N = 64 and 0.66 ms at N = 256. At N = 64 and 256 a second annealing iteration adds about 0.7 ms to alpha's step; at N = 4096, 4 iterations take 1.24 times as long as one.

### `python experiments/e4_timing.py --spread`

How the number of Euler steps changes the spread of the flow policy's chunks. Draws 200 chunks from the start of `symmetric_scene()` for each number of steps in `EULER_COUNTS` = (1, 2, 5, 10), always with generator seed 0, so every row starts from the same noise. Needs `checkpoints/flow.pt`. Prints per number of steps the standard deviation over the chunks averaged over their 32 numbers, the standard deviation of the final y of their rollouts, and the share of rollouts ending above y = 5:

| Euler steps | Chunk std (m/s^2) | Final y std (m) | Above y = 5 |
|---|---|---|---|
| 1 | 0.250 | 0.254 | 89.5% |
| 2 | 0.263 | 0.184 | 94.5% |
| 5 | 0.492 | 0.338 | 87.5% |
| 10 | 0.575 | 0.388 | 85.0% |

Saves nothing.

### `python experiments/e4_timing.py --euler`

What fewer Euler steps do to beta and gamma: beta, and gamma at N = 64 and 256, with 1, 2 and 5 steps on the 200 test scenes through `evaluate()`. The rows with 10 steps are read from `results/eval/beta.csv`, `gamma_N64.csv` and `gamma_N256.csv` and never rerun; `alpha_N64.csv` and `alpha_N256.csv` are read for the paired differences, and `results/e4_timing.csv` for the milliseconds (left empty if it is missing). `--threads` has no effect here. About 2.7 minutes on the reference machine.

Saves:

- `results/e4/beta_E<k>.csv`, `results/e4/gamma_N<N>_E<k>.csv`: one row per episode with k Euler steps, columns of `results/eval/`.
- `results/e4_euler.csv`: one row per controller, N and `n_euler`: success rate with its 95% Wilson interval, number of collisions, mean cost of successes with SE, mean `w_policy` over episodes, the paired cost difference to alpha at the same N on the scenes both solve (`n_paired`, `diff_ga`, `se_ga`, `cheaper_ga`; empty for beta) and `median_ms`.

| Controller | Euler steps | Success (95% CI) | Collisions | Cost of successes | w_policy | Paired - alpha | Median ms |
|---|---|---|---|---|---|---|---|
| beta | 1 | 20.0% (15.0-26.1%) | 160 | 2656.1 +- 275.1 | - | - | 0.26 |
| beta | 2 | 15.0% (10.7-20.6%) | 170 | 2589.4 +- 313.2 | - | - | 0.37 |
| beta | 5 | 16.0% (11.6-21.7%) | 168 | 2502.4 +- 276.7 | - | - | 0.68 |
| beta | 10 | 13.5% (9.4-18.9%) | 173 | 2244.4 +- 267.8 | - | - | 1.20 |
| gamma, N = 64 | 1 | 99.0% (96.4-99.7%) | 2 | 1254.2 +- 21.3 | 0.715 | -77.8 +- 10.0 | 1.47 |
| gamma, N = 64 | 2 | 99.5% (97.2-99.9%) | 1 | 1246.6 +- 22.1 | 0.793 | -84.5 +- 12.5 | 1.74 |
| gamma, N = 64 | 5 | 99.0% (96.4-99.7%) | 2 | 1213.1 +- 18.4 | 0.835 | -116.6 +- 9.2 | 2.51 |
| gamma, N = 64 | 10 | 100% (98.1-100%) | 0 | 1218.9 +- 23.8 | 0.845 | -113.3 +- 15.6 | 3.77 |
| gamma, N = 256 | 1 | 99.5% (97.2-99.9%) | 1 | 1205.4 +- 18.0 | 0.716 | -51.8 +- 5.7 | 2.32 |
| gamma, N = 256 | 2 | 100% (98.1-100%) | 0 | 1198.9 +- 17.9 | 0.819 | -61.5 +- 5.2 | 2.99 |
| gamma, N = 256 | 5 | 99.5% (97.2-99.9%) | 1 | 1180.1 +- 17.6 | 0.863 | -76.2 +- 5.2 | 4.94 |
| gamma, N = 256 | 10 | 100% (98.1-100%) | 0 | 1182.6 +- 18.7 | 0.873 | -77.7 +- 7.4 | 8.18 |

The milliseconds here are those of the timing run before `--euler`; a later `python experiments/e4_timing.py` changes them in the second decimal only.

### `python experiments/e4_timing.py --report`

Time against quality, from files on disk; runs no episode. Needs `results/e4_timing.csv`, the test-set runs of alpha for every N up to 8192, of gamma for `E1_NS` and of the expert in `results/eval/`, the per-episode files of `--euler` in `results/e4/`, and `checkpoints/flow.pt` (for its training time). Success and cost are computed from the per-episode files, because the paired differences need them. Times are medians with 1 thread. A few seconds.

- Budgets (`BUDGETS` = 2, 5, 10, 20 ms): alpha's largest N whose median fits, gamma's largest N with 10 Euler steps, and gamma's run with the lowest mean cost among every N and number of Euler steps that fit, each with the paired cost difference to that budget's alpha; "none" if nothing fits.
- Break-even price of a rollout: N_alpha is the smallest alpha N whose paired cost difference alpha - gamma (N = 64, 10 Euler steps) is not above 0 by more than its SE. Then c* = policy_ms / (N_alpha - 64): gamma is the faster of the two only if a rollout costs more than about c*. Printed next to the fitted c.
- Offline cost: data collection (`COLLECT_SECONDS`, 7.8 min on the reference machine) plus the checkpoint's `train_seconds`, and the control steps and hours at 10 Hz after which the time saved per step against that alpha repays it, or that it never does.

Saves:

- `results/e4_budget.csv`: one row per budget and choice.
- `results/e4_offline.csv`: one row with the break-even and offline-cost numbers; the repayment columns are empty when gamma saves no time.
- `results/e4_pareto.png` and `.pdf`: (a) success rate with Wilson intervals and (b) mean cost of successes +- SE against median ms on a log axis, points labeled with N, gamma with 2 and 5 Euler steps as open markers, the expert as a star, dotted lines at the budgets. The inset of (b) enlarges the low-cost end without error bars.
- `results/e4_phases.png` and `.pdf`: mean ms per step split into policy, rollouts + cost and other, with the total at the end of each bar.

Results:

| Budget (ms) | alpha | gamma, 10 Euler steps | gamma, lowest cost | Paired cost, lowest-cost gamma - alpha |
|---|---|---|---|---|
| 2 | N = 256, 1260.3 | none | N = 64, 2 steps, 1246.6 | -13.1 +- 11.8 |
| 5 | N = 2048, 1214.1 | N = 64, 1218.9 | N = 256, 5 steps, 1180.1 | -30.8 +- 4.2 |
| 10 | N = 4096, 1206.1 | N = 256, 1182.6 | N = 256, 5 steps, 1180.1 | -22.7 +- 4.5 |
| 20 | N = 4096, 1206.1 | N = 256, 1182.6 | N = 256, 5 steps, 1180.1 | -22.7 +- 4.5 |

Break-even: N_alpha = 1024, c* = 2.90 us per rollout, fitted c = 2.40 us. Gamma (N = 64, 10 Euler steps) takes 1.04 ms per step more than that alpha, so the 580 s of offline cost are never repaid in time.

With 10 Euler steps gamma ties with alpha at N = 64 (3.78 ms; +4.8 +- 14.4 against alpha at N = 2048, 4.76 ms) and is cheaper from N = 128 on (5.22 ms; -17.8 +- 4.9 against N = 4096, 8.84 ms, and -11.1 +- 5.0 against N = 8192, 21.05 ms). With 2 steps, N = 256 (2.98 ms) is already cheaper than alpha at N = 1024 (2.73 ms) by 24.4 +- 4.0. Among gamma's own runs at N = 256, 5 Euler steps instead of 10 change the cost by +1.1 +- 5.7 (paired) and the time from 8.21 to 4.93 ms; 2 steps cost 16.3 +- 6.3 more. At 20 ms the expert (14.22 ms) fits as well and has the lowest mean cost, 1164.9, with 99.0% success. The lowest-cost gamma run of a budget is chosen on the same test scenes it is scored on, which favors it slightly.

### `python experiments/e5_dial.py`

Experiment E5: annealed MPPI without the policy (dial, delta) and with it (dial_gamma, epsilon) against alpha and gamma with the same total number of rollouts, on the 200 test scenes. `iter` is dial with beta1 = beta2 = inf: the same iterations with constant noise.

- Runs: dial, dial_gamma and iter for N in {16, 64, 256} and `n_anneal` in {2, 4}; dial at N = 1024 and 4096 with `n_anneal` = 4; dial and dial_gamma at N = 64 with both `n_anneal` on the E2 conditions rotated and many. alpha and gamma are read from `results/eval/` (alpha up to N = 4096) and `results/e2/` and never rerun.
- `--only RUN ...`: evaluate only these runs, e.g. `--only dial_N64_I2 rotated_dialgamma_N64_I2`; the report always covers every CSV on disk.
- `--plot-only`: run nothing; print the report and redraw the figure.
- `--gifs`: instead of the experiment, replay dial and dial_gamma (N = 64, `n_anneal` = 2) on the rotated test scene 10032, where gamma times out near the goal (its replay is `results/e2/replay/rotated_gamma_10032.gif`), and on the normal test scene 10000. Prints every step, then per episode the outcome, the steps and the smallest distance to the goal. The frames show the samples of the last iteration, all Gaussian; the policy weight in the text box is that of the first. Saves `results/e5/replay/<name>_<seed>.gif` and `_last10.png`.
- `--modes`: instead of the experiment, dial and dial_gamma (N = 64, `n_anneal` = 2) on the 210 near-symmetric scenes of E3, each episode with the controller seed of its scene (`E3_SEEDS`). Prints success, the share of episodes passing left of the blocker, the mean cost and the steps, next to `alpha_lam1` and `gamma_lam1` read from `results/e3_modes.csv`, and saves them in `results/e5_modes.csv`. About 1 minute.

The runs behind the CSVs took about 5.5 minutes with 6 processes in parallel on the reference machine; one after the other they take longer. Their `ms_per_step` was therefore measured on a loaded machine; use `results/e4_timing.csv` for times.

Saves:

- `results/e5/<run>.csv`, with runs named `dial_N<N>_I<n_anneal>`, `dialgamma_...`, `iter_...` and with the prefix `rotated_` or `many_` on a shifted condition: one row per episode, columns of `results/eval/` plus `n_anneal`.
- `results/e5_dial.csv`: one row per run and per alpha and gamma reference: the summary of `evaluate.py`, the mean `w_policy` and the paired cost differences to alpha and to gamma at the same N and condition (only to alpha for N = 1024 and 4096).
- `results/e5_dial.png` and `.pdf`: (a) paired cost difference to alpha at the same N +- SE for N in {16, 64, 256}: gamma, and dial, iter and dial_gamma with 2 iterations; (b) mean cost of successes +- SE against median ms per step on a log axis, points labeled with N (64 and up): alpha, gamma with 10 and with 5 Euler steps, and dial with 4 iterations; (c) success rate with its 95% Wilson interval on nominal, many and rotated at N = 64 (iterations: 2), axis from 90%. Besides `e5_dial.csv` it reads `results/e1_paired.csv` and `results/e1_gamma.csv` (gamma), `results/e4_timing.csv` (times) and `results/e4_euler.csv` (5 Euler steps).

Results on the nominal test scenes (I = `n_anneal`; paired differences are the run's cost minus the reference's at the same N, on the scenes both solve; median ms from `results/e4_timing.csv`, "-" where not timed):

| N | Controller | I | Success (95% CI) | Collisions / timeouts | Cost of successes | Paired - alpha | Paired - gamma | Median ms |
|---|---|---|---|---|---|---|---|---|
| 16 | alpha | - | 98.5% (95.7-99.5%) | 3 / 0 | 1539.1 +- 36.2 | - | - | 0.78 |
| 16 | gamma | - | 97.5% (94.3-98.9%) | 5 / 0 | 1342.5 +- 36.4 | -207.8 +- 38.3 | - | 2.65 |
| 16 | dial | 2 | 99.0% (96.4-99.7%) | 2 / 0 | 1551.0 +- 30.4 | +5.0 +- 33.0 | +217.1 +- 35.1 | - |
| 16 | dial_gamma | 2 | 95.0% (91.0-97.3%) | 10 / 0 | 1447.2 +- 47.8 | -82.5 +- 52.6 | +132.6 +- 39.6 | - |
| 16 | iter | 2 | 99.5% (97.2-99.9%) | 1 / 0 | 1583.7 +- 45.6 | +39.9 +- 30.2 | +225.3 +- 50.0 | - |
| 16 | dial | 4 | 96.0% (92.3-98.0%) | 8 / 0 | 1756.5 +- 58.7 | +249.0 +- 52.8 | +400.9 +- 61.1 | - |
| 16 | dial_gamma | 4 | 85.0% (79.4-89.3%) | 30 / 0 | 1528.3 +- 49.5 | +21.0 +- 51.3 | +224.4 +- 46.5 | - |
| 16 | iter | 4 | 94.0% (89.8-96.5%) | 12 / 0 | 1811.2 +- 62.3 | +286.1 +- 48.6 | +472.7 +- 64.4 | - |
| 64 | alpha | - | 100% (98.1-100%) | 0 / 0 | 1332.2 +- 20.1 | - | - | 0.87 |
| 64 | gamma | - | 100% (98.1-100%) | 0 / 0 | 1218.9 +- 23.8 | -113.3 +- 15.6 | - | 3.78 |
| 64 | dial | 2 | 100% (98.1-100%) | 0 / 0 | 1296.8 +- 21.4 | -35.5 +- 9.9 | +77.8 +- 16.4 | 1.60 |
| 64 | dial_gamma | 2 | 97.5% (94.3-98.9%) | 5 / 0 | 1225.5 +- 20.9 | -102.0 +- 11.4 | +30.5 +- 8.8 | 3.86 |
| 64 | iter | 2 | 100% (98.1-100%) | 0 / 0 | 1309.0 +- 25.9 | -23.2 +- 16.0 | +90.1 +- 16.3 | - |
| 64 | dial | 4 | 99.5% (97.2-99.9%) | 1 / 0 | 1294.5 +- 23.8 | -38.2 +- 13.5 | +75.3 +- 18.9 | 3.02 |
| 64 | dial_gamma | 4 | 98.0% (95.0-99.2%) | 4 / 0 | 1274.5 +- 25.3 | -54.4 +- 16.8 | +59.2 +- 19.7 | - |
| 64 | iter | 4 | 99.5% (97.2-99.9%) | 1 / 0 | 1332.2 +- 29.9 | +1.7 +- 20.9 | +115.1 +- 24.4 | - |
| 256 | alpha | - | 100% (98.1-100%) | 0 / 0 | 1260.3 +- 19.2 | - | - | 1.23 |
| 256 | gamma | - | 100% (98.1-100%) | 0 / 0 | 1182.6 +- 18.7 | -77.7 +- 7.4 | - | 8.21 |
| 256 | dial | 2 | 100% (98.1-100%) | 0 / 0 | 1226.2 +- 19.3 | -34.1 +- 6.4 | +43.6 +- 8.2 | 1.98 |
| 256 | dial_gamma | 2 | 100% (98.1-100%) | 0 / 0 | 1198.6 +- 21.2 | -61.7 +- 13.1 | +16.1 +- 13.6 | 6.22 |
| 256 | iter | 2 | 100% (98.1-100%) | 0 / 0 | 1222.9 +- 19.2 | -37.4 +- 7.0 | +40.3 +- 8.6 | - |
| 256 | dial | 4 | 99.5% (97.2-99.9%) | 1 / 0 | 1213.2 +- 19.5 | -48.0 +- 8.1 | +29.3 +- 6.4 | 3.41 |
| 256 | dial_gamma | 4 | 99.0% (96.4-99.7%) | 2 / 0 | 1219.3 +- 25.7 | -35.5 +- 18.7 | +42.3 +- 18.0 | - |
| 256 | iter | 4 | 100% (98.1-100%) | 0 / 0 | 1205.9 +- 17.8 | -54.4 +- 5.0 | +23.3 +- 6.6 | - |
| 1024 | alpha | - | 100% (98.1-100%) | 0 / 0 | 1223.2 +- 18.6 | - | - | 2.73 |
| 1024 | dial | 4 | 99.5% (97.2-99.9%) | 1 / 0 | 1195.2 +- 20.6 | -24.3 +- 10.8 | - | 4.85 |
| 4096 | alpha | - | 100% (98.1-100%) | 0 / 0 | 1206.1 +- 18.2 | - | - | 8.84 |
| 4096 | dial | 4 | 99.0% (96.4-99.7%) | 2 / 0 | 1160.4 +- 16.6 | -39.0 +- 3.3 | - | 10.98 |

At equal N gamma is cheaper than delta everywhere. Two iterations make delta cheaper than alpha at N = 64 and 256 but not at N = 16, where each iteration has only 8 samples. The gain comes mostly from iterating rather than from the decreasing noise: with I = 2, dial - iter is -12.3 +- 17.1 at N = 64 and +3.3 +- 7.3 at N = 256; with I = 4 the decrease helps at N = 64 (-40.3 +- 18.8) and not at N = 256 (+6.5 +- 7.5). Epsilon is cheaper than delta with I = 2 but never cheaper than gamma, and collides more often than gamma at N = 16 and 64.

Results on the shifted scenes of E2 (N = 64):

| Condition | Controller | I | Success (95% CI) | Collisions / timeouts | Cost of successes | Paired - alpha | Paired - gamma |
|---|---|---|---|---|---|---|---|
| rotated | alpha | - | 100% (98.1-100%) | 0 / 0 | 1352.5 +- 22.6 | - | - |
| rotated | gamma | - | 96.5% (93.0-98.3%) | 5 / 2 | 1263.7 +- 21.3 | -81.5 +- 13.3 | - |
| rotated | dial | 2 | 99.5% (97.2-99.9%) | 1 / 0 | 1293.3 +- 19.8 | -56.4 +- 10.2 | +24.4 +- 10.2 |
| rotated | dial_gamma | 2 | 98.5% (95.7-99.5%) | 3 / 0 | 1266.2 +- 26.5 | -79.4 +- 20.2 | +1.8 +- 18.5 |
| rotated | dial | 4 | 100% (98.1-100%) | 0 / 0 | 1342.1 +- 37.5 | -10.4 +- 31.2 | +68.8 +- 31.3 |
| rotated | dial_gamma | 4 | 96.0% (92.3-98.0%) | 8 / 0 | 1333.0 +- 35.9 | -11.8 +- 28.5 | +73.3 +- 28.4 |
| many | alpha | - | 100% (98.1-100%) | 0 / 0 | 1711.3 +- 33.4 | - | - |
| many | gamma | - | 98.0% (95.0-99.2%) | 4 / 0 | 1625.8 +- 38.3 | -71.3 +- 32.5 | - |
| many | dial | 2 | 100% (98.1-100%) | 0 / 0 | 1673.9 +- 32.2 | -37.5 +- 15.8 | +34.0 +- 32.1 |
| many | dial_gamma | 2 | 98.5% (95.7-99.5%) | 3 / 0 | 1625.9 +- 35.6 | -81.8 +- 26.2 | -11.1 +- 35.0 |
| many | dial | 4 | 99.5% (97.2-99.9%) | 1 / 0 | 1677.7 +- 34.2 | -33.1 +- 18.3 | +35.8 +- 30.7 |
| many | dial_gamma | 4 | 95.0% (91.0-97.3%) | 10 / 0 | 1759.5 +- 51.7 | +60.3 +- 40.2 | +103.1 +- 45.9 |

On rotated, gamma's two timeouts (scenes 10032 and 10122) are stalls near the goal; delta and epsilon have no timeout in any run. With I = 4 epsilon collides more often than with I = 2 on both conditions.

Comparisons at similar time (paired cost on the scenes both solve; these pairs are computed from the per-episode files and are not in `e5_dial.csv`):

| First (median ms) | Second (median ms) | Paired cost, first - second |
|---|---|---|
| gamma, N = 256, 5 Euler steps (4.93) | dial, N = 1024, I = 4 (4.85) | -15.1 +- 10.7 |
| gamma, N = 256, 10 Euler steps (8.21) | dial, N = 4096, I = 4 (10.98) | +15.2 +- 6.4 |
| gamma, N = 256, 5 Euler steps (4.93) | dial, N = 4096, I = 4 (10.98) | +16.2 +- 4.1 |
| dial, N = 4096, I = 4 (10.98) | alpha, N = 8192 (21.05) | -32.0 +- 3.2 |
| dial, N = 4096, I = 4 (10.98) | expert (14.23) | -3.2 +- 5.2 |

Results of `--modes`:

| Run | Success (95% CI) | Passes left | Cost of successes | Steps |
|---|---|---|---|---|
| alpha_lam1 | 100% (98.2-100%) | 53.3% | 1056.6 +- 2.5 | 47.5 |
| gamma_lam1 | 100% (98.2-100%) | 71.0% | 988.0 +- 0.9 | 47.5 |
| dial_I2 | 100% (98.2-100%) | 51.0% | 1032.0 +- 1.9 | 48.8 |
| dialgamma_I2 | 100% (98.2-100%) | 62.4% | 995.7 +- 1.0 | 46.0 |

### `python experiments/e5_dial.py --tune`

The annealing temperatures of delta (`make_dial`) on the 20 tuning scenes: beta1 and beta2 in {0.5, 1, 2, inf} (inf = no decay) with `n_anneal` 2 and 4 at N = 64, and alpha at N = 64, through `evaluate()`. Nothing is written to `results/eval/` and the test set is not used. About 1.5 minutes on the reference machine.

- Prints one table per `n_anneal`: successes, mean cost of successes +- SE, the paired cost difference to alpha on the scenes both solve, the share where delta is cheaper, and the mean ESS (of the last iteration, so out of N / `n_anneal` samples).
- Chooses one pair for both `n_anneal`: the most successes summed over them, then the lowest mean cost. Prints it next to the defaults of `make_dial`, and the paired difference to (inf, inf) of the choice and of the best finite pair, with the cost of a scene averaged over both `n_anneal`; it says whether they are within one SE.
- The choice is (2, 2), the default: 40/40 successes, mean cost 1293.9, and -12.9 +- 13.9 against (inf, inf), within one SE.
- Saves `results/e5_tune.csv`: one row for alpha and one per `n_anneal` and pair.

### `python experiments/e6_unicycle.py`

Experiment E6: the controllers on the unicycle, on the 200 gap scenes of `E6_TEST_SEEDS` with the map cost, through `evaluate()`. Every policy comes from `checkpoints/flow_unicycle.pt` (run `python flow_policy.py --env unicycle` first). The runs:

- alpha, gamma and delta (`make_dial` with 2 iterations) for N in {4, 8, 16, 32, 64, 128, 256} (`E6_NS`);
- alpha with N = 1024, and delta with N = 1024 in 4 iterations;
- gamma with 5 instead of 10 Euler steps at N = 64 and 256;
- beta and the expert.

Options:

- `--only RUN ...`: evaluate only these runs, e.g. `--only alpha_N64 gamma_N64_E5 dial_N64_I2`; the report always covers every CSV on disk.
- `--plot-only`: run nothing, report and redraw the figure from the CSV files. The figure needs `results/e6_timing.csv`, so run this after `--timing`; without it the report is printed and the figure skipped.
- `--timing`: instead of the experiment, the milliseconds per control step of every run, measured as in `python experiments/e4_timing.py` (one thread, first 20 test scenes, 2 rounds, all controllers in turn). Close every other application first. With `--quick` one scene and one round, nothing saved.
- `--plain`: instead of the experiment, alpha and gamma with N = 64 and 256 (`E6_PLAIN_NS`) on the same scenes with the straight-line goal cost, W_G * ||p - g||^2, in place of the map cost (`use_map=False`). The policy is the same one, not retrained, and its observation still holds the descent direction of the distance map, so gamma keeps this information while alpha has none of it. Reports success, collisions, timeouts and mean `w_policy`, and no costs, because the costs of the two versions are not comparable. Works with `--only` (e.g. `--plain --only plain_alpha_N64`) and `--plot-only`. About 3 minutes as four `--only` processes in parallel with one thread each.
- `--gifs`: instead of the experiment, replays of alpha and gamma (N = 64) into `results/e6/replay/`, as `python evaluate.py --replay`, about 2.3 minutes. Both controllers run on the first test seed where alpha timed out and gamma succeeded (40002), where alpha collided and gamma succeeded (40109), and where gamma failed and alpha succeeded (40144). The seeds are read from `results/e6/alpha_N64.csv` and `gamma_N64.csv`. The robot is a triangle pointing along its heading, and the level sets of the distance map are faint lines in the background, 1 m apart. In the printed table `ux` and `uy` are the acceleration and the turning rate, and `wall gap` is the distance to the world border.

The report prints:

- per run the summary of `evaluate.py`, the mean `w_policy`, and the collisions by what was hit, each with its median step: `border` (the world's edge, `wall` in the per-episode files), `gap wall` (a segment of the wall with the gaps) or `extra circle`;
- per N, gamma against alpha and against delta: the number of scenes only gamma solves and only the other solves; against alpha also, on the scenes both solve, the mean and median cost difference and the share where gamma is cheaper.

Saves:

- `results/e6/<run>.csv`: per-episode rows with the columns of `results/eval/`, for the runs `alpha_N<N>`, `gamma_N<N>`, `gamma_N<N>_E5`, `dial_N<N>_I<I>`, `beta` and `expert`. The times in these files depend on what else was running; use `--timing` for them.
- `results/e6_unicycle.csv`: one row per run; the comparisons are on gamma's rows.
- `results/e6/plain_alpha_N<N>.csv`, `results/e6/plain_gamma_N<N>.csv` and `results/e6_plain.csv` (only with `--plain`): the per-episode rows, whose cost column uses the straight-line distance, and one row per run.
- `results/e6_timing.csv` (only with `--timing`): the columns of `results/e4_timing.csv`.
- `results/e6_unicycle.png` and `.pdf`: success rate with 95% Wilson intervals, one y axis for three panels. (a) The double integrator of E1, alpha and gamma against N from 8 to 256 (`results/e1_alpha.csv`, `results/e1_gamma.csv`). (b) The unicycle against N, with beta (dotted) and the expert (dashed). (c) The unicycle against the median milliseconds per control step, with gamma at 5 Euler steps as open diamonds. Delta with 4 iterations (N = 1024) is an open square in (b) and (c), not joined to the runs with 2 iterations.

Results on the 200 test scenes. The border, gap wall and extra circle columns count the collisions, with their median step in parentheses; the costs are over different sets of successes; w_policy is the mean over episodes; the median ms are from `results/e6_timing.csv`, one thread:

| Run | N | Success (95% CI) | Collisions / timeouts | Border | Gap wall | Extra circle | Cost of successes | w_policy | Median ms |
|---|---|---|---|---|---|---|---|---|---|
| alpha | 4 | 46.0% (39.2-52.9%) | 103 / 5 | 54 (68) | 45 (29) | 4 (8.5) | 2042.6 +- 207.2 | - | 1.47 |
| alpha | 8 | 65.5% (58.7-71.7%) | 62 / 7 | 52 (73.5) | 7 (28) | 3 (10) | 1892.2 +- 170.9 | - | 1.49 |
| alpha | 16 | 79.5% (73.4-84.5%) | 27 / 14 | 25 (67) | 1 (24) | 1 (6) | 1935.4 +- 153.6 | - | 1.51 |
| alpha | 32 | 84.5% (78.8-88.9%) | 13 / 18 | 12 (86) | 0 | 1 (6) | 1903.0 +- 162.8 | - | 1.56 |
| alpha | 64 | 91.0% (86.2-94.2%) | 4 / 14 | 3 (100) | 0 | 1 (5) | 1802.6 +- 139.9 | - | 1.67 |
| alpha | 128 | 95.0% (91.0-97.3%) | 1 / 9 | 0 | 0 | 1 (6) | 1831.4 +- 139.8 | - | 1.86 |
| alpha | 256 | 95.5% (91.7-97.6%) | 1 / 8 | 0 | 0 | 1 (6) | 1770.7 +- 133.8 | - | 2.28 |
| alpha | 1024 | 97.0% (93.6-98.6%) | 1 / 5 | 0 | 0 | 1 (6) | 1725.5 +- 93.0 | - | 4.78 |
| gamma | 4 | 68.5% (61.8-74.5%) | 61 / 2 | 5 (64) | 52 (23) | 4 (8) | 1993.1 +- 142.7 | 0.695 | 3.30 |
| gamma | 8 | 83.0% (77.2-87.6%) | 32 / 2 | 6 (65) | 25 (22) | 1 (5) | 1762.3 +- 112.0 | 0.747 | 3.49 |
| gamma | 16 | 91.5% (86.8-94.6%) | 15 / 2 | 4 (74.5) | 10 (23.5) | 1 (5) | 1854.9 +- 115.7 | 0.812 | 3.69 |
| gamma | 32 | 93.5% (89.2-96.2%) | 7 / 6 | 4 (64.5) | 2 (22) | 1 (6) | 1841.9 +- 163.1 | 0.840 | 4.09 |
| gamma | 64 | 99.0% (96.4-99.7%) | 1 / 1 | 0 | 0 | 1 (6) | 1840.3 +- 109.6 | 0.881 | 4.88 |
| gamma | 128 | 98.5% (95.7-99.5%) | 1 / 2 | 0 | 0 | 1 (6) | 1822.9 +- 114.8 | 0.889 | 6.41 |
| gamma | 256 | 98.5% (95.7-99.5%) | 1 / 2 | 0 | 0 | 1 (5) | 1807.9 +- 109.2 | 0.900 | 9.55 |
| gamma, 5 Euler steps | 64 | 98.5% (95.7-99.5%) | 3 / 0 | 2 (51.5) | 0 | 1 (6) | 1854.6 +- 118.9 | 0.859 | 3.61 |
| gamma, 5 Euler steps | 256 | 98.5% (95.7-99.5%) | 1 / 2 | 0 | 0 | 1 (6) | 1737.1 +- 99.3 | 0.892 | 6.28 |
| delta | 4 | 20.0% (15.0-26.1%) | 157 / 3 | 60 (67) | 90 (29) | 7 (13) | 2111.1 +- 282.3 | - | 2.91 |
| delta | 8 | 54.0% (47.1-60.8%) | 85 / 7 | 57 (70) | 24 (26.5) | 4 (8) | 1950.3 +- 182.8 | - | 2.92 |
| delta | 16 | 75.5% (69.1-80.9%) | 40 / 9 | 37 (64) | 2 (27.5) | 1 (6) | 1665.3 +- 97.2 | - | 2.96 |
| delta | 32 | 87.0% (81.6-91.0%) | 14 / 12 | 12 (70) | 0 | 2 (7) | 2118.3 +- 211.2 | - | 3.01 |
| delta | 64 | 91.0% (86.2-94.2%) | 8 / 10 | 6 (96.5) | 1 (40) | 1 (6) | 1891.3 +- 141.6 | - | 3.11 |
| delta | 128 | 91.5% (86.8-94.6%) | 5 / 12 | 4 (93.5) | 0 | 1 (6) | 1817.5 +- 133.4 | - | 3.33 |
| delta | 256 | 94.0% (89.8-96.5%) | 2 / 10 | 1 (81) | 0 | 1 (5) | 1825.7 +- 139.0 | - | 3.72 |
| delta, 4 iterations | 1024 | 97.0% (93.6-98.6%) | 1 / 5 | 0 | 0 | 1 (6) | 1828.1 +- 120.2 | - | 9.07 |
| beta | - | 23.0% (17.7-29.3%) | 154 / 0 | 2 (86.5) | 127 (21) | 25 (10) | 3150.6 +- 343.3 | - | 1.45 |
| expert | 2048 | 98.5% (95.7-99.5%) | 1 / 2 | 0 | 0 | 1 (6) | 1746.1 +- 99.7 | - | 24.46 |

Gamma against alpha and delta (2 iterations) at the same N: scenes only one of them solves, and the cost difference on the scenes gamma and alpha both solve:

| N | Only gamma / only alpha | Both | Mean gamma - alpha | Median | Gamma cheaper | Only gamma / only delta |
|---|---|---|---|---|---|---|
| 4 | 56 / 11 | 81 | -327.7 +- 137.6 | -147.0 | 91.4% | 100 / 3 |
| 8 | 43 / 8 | 123 | -425.7 +- 159.3 | -111.5 | 95.1% | 61 / 3 |
| 16 | 30 / 6 | 153 | -322.6 +- 99.6 | -83.9 | 96.1% | 36 / 4 |
| 32 | 26 / 8 | 161 | -207.8 +- 84.3 | -61.2 | 98.1% | 19 / 6 |
| 64 | 17 / 1 | 181 | -200.0 +- 78.1 | -43.1 | 96.7% | 17 / 1 |
| 128 | 7 / 0 | 190 | -124.5 +- 77.5 | -33.2 | 96.3% | 14 / 0 |
| 256 | 6 / 0 | 191 | -121.4 +- 67.5 | -27.6 | 95.3% | 9 / 0 |

What the runs show:

- Gamma succeeds more often than alpha at every N from 4 to 256; the 95% intervals are apart up to N = 64 and overlap from N = 128 on. On the double integrator of E1 gamma never succeeds more often than alpha.
- How alpha fails: at N = 4, 54 of its 108 failures are collisions with the border and 45 with the gap wall. At N = 64 it no longer hits the gap wall, and 14 of its 18 failures are timeouts. In the replay of 40002 it slows down beside the gap, none of its 64 samples turns through it, and it times out after 200 steps; gamma turns through the gap and reaches the goal in 99 steps.
- Delta with 2 iterations is below gamma at every N from 4 to 256, worse than alpha at N = 4 and 8 and close to it from N = 16 on.
- At equal N gamma takes 2.2-4.2 times as long per step as alpha (N = 4 to 256).
- At nearly equal time, as scenes only gamma solves / only the other solves: gamma N = 64 (4.88 ms) against alpha N = 1024 (4.78 ms) 5 / 1, too few to call; gamma N = 64 with 5 Euler steps (3.61 ms) against delta N = 256 (3.72 ms) 11 / 2; gamma N = 256 (9.55 ms) against delta N = 1024 (9.07 ms) 3 / 0, too few to call. Gamma N = 64 against delta N = 1024, which takes almost twice as long: 4 / 0.

`--plain`, the straight-line goal cost:

| Run | N | Success (95% CI) | Collisions / timeouts | w_policy | Success with the map cost |
|---|---|---|---|---|---|
| alpha | 64 | 50.5% (43.6-57.4%) | 27 / 72 | - | 91.0% |
| alpha | 256 | 66.5% (59.7-72.7%) | 12 / 55 | - | 95.5% |
| gamma | 64 | 86.5% (81.1-90.6%) | 19 / 8 | 0.681 | 99.0% |
| gamma | 256 | 89.5% (84.5-93.0%) | 8 / 13 | 0.702 | 98.5% |

With the straight-line distance the wall is a local minimum of the cost. The policy's observation still holds the direction of the shortest path, so this does not show that gamma works without that information.

### `python experiments/e6_sample_cost.py`

A projection from E6, not an experiment: which success rate each controller could reach within one control period (`BUDGET_MS`, 100 ms) if simulating one sample were more expensive, as with a heavier simulator. It runs no episode and no timing; it reads the per-episode files in `results/e6/` and `results/e6_timing.csv`, so run `python experiments/e6_unicycle.py` and its `--timing` first.

- A sample is assumed to cost c ms, so a control step takes `fixed_ms` + c * N. `fixed_ms` is the measured `policy_ms` + `other_ms` of that run; c * N replaces the measured `rollout_ms`. The cost is therefore proportional to the number of samples, with no gain from simulating them in a batch.
- For alpha, delta (2 iterations, 4 at N = 1024) and gamma (10 Euler steps), the largest N that was run and fits the budget, with the success rate measured in E6 for that run. Nothing is interpolated between the values of N. Beta simulates nothing, so its success rate doesn't depend on c.
- Today's c is the slope of a line fitted to alpha's `rollout_ms` against N.

Prints the table for today's c and c = 0.1, 1, 2, 5, 10 and 20 ms, with the speed against real time (H * DT / c), then per controller the smallest N with at least 90% success and the largest c at which it still fits. Saves:

- `results/e6_sample_cost.csv`: one row per c and controller; `sample_ms` is c, `step_ms` is `fixed_ms` + c * N, and `min_N_90` and `max_sample_ms_90` repeat the 90% limit of the controller.
- `results/e6_sample_cost.png` and `.pdf`: (a) the N that fits and (b) its success rate with 95% Wilson bands, against c; the vertical line is today's c.

The success rates are measured; every cost per sample except today's is assumed.

| ms per sample | Speed against real time | Alpha: N, success | Delta: N, success | Gamma: N, success |
|---|---|---|---|---|
| 0.0029 (today) | 551315 | 1024, 97.0% | 1024, 97.0% | 256, 98.5% |
| 0.1 | 16000 | 256, 95.5% | 256, 94.0% | 256, 98.5% |
| 1 | 1600 | 64, 91.0% | 64, 91.0% | 64, 99.0% |
| 2 | 800 | 32, 84.5% | 32, 87.0% | 32, 93.5% |
| 5 | 320 | 16, 79.5% | 16, 75.5% | 16, 91.5% |
| 10 | 160 | 8, 65.5% | 8, 54.0% | 8, 83.0% |
| 20 | 80 | 4, 46.0% | 4, 20.0% | 4, 68.5% |

| Controller | Smallest N with at least 90% | Success (95% CI) | Largest ms per sample |
|---|---|---|---|
| alpha | 64 | 91.0% (86.2-94.2%) | 1.56 |
| delta | 64 | 91.0% (86.2-94.2%) | 1.56 |
| gamma | 16 | 91.5% (86.8-94.6%) | 6.11 |

The N are powers of 2, so the 90% limits are coarse, and all three intervals include 90%.

### Files in `results/`

Every file in `results/` and the command that makes it:

| File | Command |
|---|---|
| `scenes.png`, `scenes.pdf`, `pd_baseline.png` | `python env.py` |
| `e6_scenes.png` | `python env_unicycle.py` |
| `random_rollouts.png` | `python cost.py` |
| `mppi_one_step.png`, `mppi_5_scenes.png`, `mppi_episode.gif` | `python mppi.py` |
| `mppi_sweep.csv`, `mppi_sweep.png` | `python mppi.py --sweep --seeds 0 1 2` |
| `mppi_sweep_lam1.csv` | `python mppi.py --sweep --lambda 1.0 --seeds 0 1 2` |
| `mppi_lambda_seeds.csv` | `python mppi.py --lambda-seeds` |
| `obs_check.png` | `python obs.py` |
| `expert_symmetric.png` | `python collect_data.py --symmetric` |
| `demo_chunks.png` | `python collect_data.py --check` |
| `demo_chunks_unicycle.png` | `python collect_data.py --env unicycle --check` |
| `fm_toy.png` | `python flow_policy.py --toy` |
| `fm_training.png` | `python flow_policy.py` (or `--plot-only` after it) |
| `fm_training_unicycle.png` | `python flow_policy.py --env unicycle` (after `python collect_data.py --env unicycle`) |
| `e6_gap_chunks.png` | `python env_unicycle.py --chunks` (after `python flow_policy.py --env unicycle`) |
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
| `e4_timing.csv` | `python experiments/e4_timing.py` (after `python flow_policy.py`) |
| `e4/beta_E<k>.csv`, `e4/gamma_N<N>_E<k>.csv` for k in {1, 2, 5} and N in {64, 256}, `e4_euler.csv` | `python experiments/e4_timing.py --euler` (after the test-set runs alpha_N64, alpha_N256, gamma_N64, gamma_N256 and beta, and `python experiments/e4_timing.py`) |
| `eval/alpha_N<N>.csv` for N in {2048, 4096, 8192} and their rows in `eval_summary.csv` | `python evaluate.py --controller alpha --N <N>` |
| `e4_budget.csv`, `e4_offline.csv`, `e4_pareto.png`, `e4_pareto.pdf`, `e4_phases.png`, `e4_phases.pdf` | `python experiments/e4_timing.py --report` (after every other E4 command, the alpha runs above, E1 and the expert) |
| `e5_tune.csv` | `python experiments/e5_dial.py --tune` |
| `e5/<run>.csv`, `e5_dial.csv`, `e5_dial.png`, `e5_dial.pdf` | `python experiments/e5_dial.py` (after E1, the alpha runs with N = 4096, E2, and `python experiments/e4_timing.py` with and without `--euler`) |
| `e5_dial.csv`, `e5_dial.png`, `e5_dial.pdf` from the CSVs on disk | `python experiments/e5_dial.py --plot-only` |
| `e5/replay/rotated_dialgamma_10032.gif`, `e5/replay/rotated_dial_10032.gif`, `e5/replay/dial_N64_I2_10000.gif`, `e5/replay/dialgamma_N64_I2_10000.gif` and their `_last10.png` | `python experiments/e5_dial.py --gifs` (after `python flow_policy.py`) |
| `e5_modes.csv` | `python experiments/e5_dial.py --modes` (after `python experiments/e3_modes.py`) |
| `e6/<run>.csv`, `e6_unicycle.csv` | `python experiments/e6_unicycle.py` (after `python flow_policy.py --env unicycle`) |
| `e6_timing.csv` | `python experiments/e6_unicycle.py --timing` (after `python flow_policy.py --env unicycle`) |
| `e6_unicycle.png`, `e6_unicycle.pdf` | `python experiments/e6_unicycle.py --plot-only` (after the two lines above and `python experiments/e1_samples.py`) |
| `e6/replay/<run>_<seed>.gif` and `_last10.png` for run in {alpha_N64, gamma_N64} and seed in {40002, 40109, 40144} | `python experiments/e6_unicycle.py --gifs` (after `python experiments/e6_unicycle.py`) |
| `e6_sample_cost.csv`, `e6_sample_cost.png`, `e6_sample_cost.pdf` | `python experiments/e6_sample_cost.py` (after `python experiments/e6_unicycle.py` and its `--timing`) |
| `e6/plain_<run>.csv` for run in {alpha_N64, alpha_N256, gamma_N64, gamma_N256}, `e6_plain.csv` | `python experiments/e6_unicycle.py --plain` (after `python flow_policy.py --env unicycle`) |
