# Diffusion-Guided MPPI

A learned flow-matching policy proposes the samples of a sampling-based model predictive controller (MPPI), so that a small sample budget gets close to an expensive expert.

Course project, Learning-Based Control, School of ECE, NTUA, 2026-27 · Nikolas Fragkos

<table>
  <tr>
    <td align="center" width="50%"><img src="results/replay/beta_10000.gif" width="380" alt="Flow policy alone on test scene 10000"><br>(β) Policy alone: collides with an obstacle after 11 steps.</td>
    <td align="center" width="50%"><img src="results/replay/gamma_N256_10000.gif" width="380" alt="Guided MPPI on test scene 10000"><br>(γ) Same policy inside MPPI, N = 256: reaches the goal in 54 steps.</td>
  </tr>
</table>

Same flow-matching policy, same test scene (seed 10000). Executed on its own, the policy takes a route through an obstacle and collides after 11 steps. Inside MPPI, its colliding chunks get no weight from the cost, and the robot reaches the goal in 54 steps (green: policy samples, blue: Gaussian samples).

Instructions for installing, running every script and reproducing every result are in [instructions.md](instructions.md).

## The idea

A 2D double integrator has to reach a goal among circular obstacles. MPPI (Williams et al. 2018) plans by sampling: at every control step it draws N control sequences of H = 16 steps around its current plan, rolls each one out through the dynamics, scores it with a trajectory cost $S$ (distance to the goal, control effort, collisions), and replaces the plan with the cost-weighted average

$$w_k = \frac{\exp(-S_k/\lambda)}{\sum_j \exp(-S_j/\lambda)}, \qquad U \leftarrow \sum_k w_k V_k .$$

The robot executes the first action and replans at the next step. The usual proposal is a Gaussian around the previous plan that knows nothing about the obstacles: on the 200 test scenes, Gaussian MPPI with N = 256 has an effective sample size of 31 on average, so most of its samples get almost no weight. This project trains a flow-matching policy on demonstrations from a high-budget MPPI expert and lets it propose half of the samples; the cost still sets the weights, so colliding chunks are filtered out, and the effective sample size at the same N = 256 rises to 72. The update needs no density of the policy, because the base distribution is taken to be the sampling distribution itself, as with alpha = 1 in Williams et al. 2018, Sec. III-D2, here extended to the policy-Gaussian mixture:

$$q^*(V) \;\propto\; \pi_\theta(V \mid o)\, \exp\big(-S(V)/\lambda\big)$$

The policy $\pi_\theta$ proposes control sequences $V$ for the observation $o$, and the cost reweights them; in guided MPPI the proposal is a half-and-half mixture of the policy and the Gaussian.

```mermaid
flowchart LR
    A["Expert MPPI<br/>2048 samples × 3 iterations"] --> B["Demonstrations<br/>995 episodes<br/>44966 (observation, 16-step chunk) pairs"]
    B --> C["Flow-matching policy<br/>observation → 16-step chunk"]
    C --> D["Guided MPPI<br/>K = round(0.5 N) policy chunks<br/>+ N − K Gaussian samples"]
    D --> E["Cost-weighted average<br/>w ∝ exp(−S/λ)"]
    E --> F["Execute the first action,<br/>replan"]
    F -->|"next state"| D
```

<p align="center">
  <img src="results/mppi_episode.gif" width="420" alt="Gaussian MPPI episode on scene 0"><br>
  <em>Gaussian MPPI (N = 256) on scene 0 in real time: 64 of its sampled rollouts, the 5 with the highest weight and the executed plan.</em>
</p>

## Why a generative policy

<p align="center"><img src="results/modes_symmetric.png" width="640" alt="Flow policy against behavior cloning on the symmetric scene"></p>

On the mirror-symmetric scene, 46 of 50 flow-policy chunks from the start end above the mirror axis y = 5 and 4 below it, so the flow policy keeps both ways around the blocker (a). Behavior cloning with an MSE loss predicts the mean of the two ways, points almost straight ahead (mean $a_y$ = −0.18 m/s²) and collides with the blocker after 19 steps (b).

## Results

(α) Gaussian MPPI, (β) flow policy alone, (γ) guided MPPI with half of its samples from the policy, (δ) annealed Gaussian MPPI, (ε) annealed MPPI with policy samples in its first iteration (E5). All rows use the same 200 test scenes, which were never used for tuning; every episode gets a fresh controller seeded by its scene seed. Times are per control step on an AMD Ryzen 5 5500U, CPU only, with PyTorch's default threads (E4 and E6 times one thread).

| Controller | Success | Mean cost of successes | ms per control step |
|---|---|---|---|
| (α) Gaussian MPPI, N = 256 | 100% | 1260.3 ± 19.2 | 1.55 |
| (β) flow policy alone | 13.5% | 2244.4 ± 267.8 | 1.30 |
| Behavior cloning (MSE) | 23.0% | 2568.9 ± 240.7 | 0.24 |
| (γ) guided MPPI, N = 64 | 100% | 1218.9 ± 23.8 | 3.41 |
| (γ) guided MPPI, N = 256 | 100% | 1182.6 ± 18.7 | 7.49 |
| (δ) annealed MPPI, N = 256 in 2 iterations | 100% | 1226.2 ± 19.3 | 1.98 † |
| (ε) annealed MPPI with the policy, N = 256 in 2 iterations | 100% | 1198.6 ± 21.2 | 6.22 † |
| Expert MPPI, 2048 samples × 3 iterations | 99.0% | 1164.9 ± 18.3 | 11.78 |

Cost is the mean ± standard error over successful episodes only; for (β) and BC it covers 13.5% and 23.0% of the scenes and is not comparable with the other rows. † Median on one thread, from E4, where (α) and (γ) with N = 256 take 1.23 and 8.21 ms.

### E1: sample efficiency

<p align="center"><img src="results/e1_samples.png" width="860" alt="E1: success, cost and time per step against N"></p>

- (γ) with N = 64 reaches a mean cost of 1218.9 ± 23.8, against 1223.2 ± 18.6 for (α) with N = 1024; both succeed on all 200 scenes.
- At N = 256, paired on the same 200 scenes, (γ) is cheaper than (α) by 77.7 ± 7.4 and cheaper on 95.5% of them; against the expert, on the 198 scenes both solve, it is +11.8 ± 8.0.
- Sampling the policy costs CPU time: every chunk is a 10-step Euler integration of the network, so at equal N (γ) takes 2.6-4.8 times as long per step as (α) (7.49 against 1.55 ms at N = 256). E1 stops at N = 1024; E4 compares the two at equal time, with (α) up to N = 8192.

### E2: distribution shift

The 200 test seeds with 8 obstacles instead of 3-5 (many), radii of 1.2-1.8 m instead of 0.5-1.2 m (large), or the scene rotated by 90 degrees so that the goal is above the start (rotated); (α) and (γ) with N = 64.

<p align="center"><img src="results/e2_ood.png" width="860" alt="E2: success, paired cost difference and policy weight per condition"></p>

<table>
  <tr>
    <td align="center" width="50%"><img src="results/e2/replay/many_beta_10000.gif" width="340" alt="Policy alone on scene 10000 with 8 obstacles"><br>(β) many, seed 10000: collides with an obstacle after 13 steps.</td>
    <td align="center" width="50%"><img src="results/e2/replay/many_gamma_10000.gif" width="340" alt="Guided MPPI on scene 10000 with 8 obstacles"><br>(γ) many, seed 10000, N = 64: reaches the goal in 54 steps.</td>
  </tr>
</table>

- (β) collapses: from 13.5% success on the nominal scenes to 5.5% (many), 1.5% (large) and 3.0% (rotated).
- (γ) holds at 98.0%, 100% and 96.5%, and on the scenes both solve it stays cheaper than (α) with the same N, by 71.3 ± 32.5, 128.8 ± 11.1 and 81.5 ± 13.3 (paired).
- The total weight of the policy samples falls from 0.845 on the nominal scenes to 0.709 (many), 0.728 (large) and 0.578 (rotated), against their 0.5 share of the samples, so the Gaussian half carries more of the update.

### E3: mode averaging

When the two ways around an obstacle cost nearly the same, the weighted average can mix samples from both sides into a plan through the obstacle. E3 runs (α) and (γ) with N = 64 at λ ∈ {0.01, 0.1, 1, 10, 100} on the symmetric scene with the blocker shifted by -0.3 to 0.3 m, 210 episodes per run.

<p align="center"><img src="results/e3_averaging.png" width="860" alt="E3: the same samples averaged at lambda 10 and 0.01"></p>

- Blends happen: (γ)'s plan entered the blocker while its cheapest sample did not 15 times, in 14 of 1050 episodes. In the deepest (a), one left policy chunk ($W_L$ = 0.63) averaged with Gaussian samples passing right ($W_R$ = 0.37, ESS 2.3) gives a plan 0.413 m inside the blocker; at λ = 0.01 the same samples give the left chunk alone, 0.228 m clear (b).
- No blend became a collision: 0 collisions in 2520 episodes (12 runs, each below 1.8% with 95% confidence). Every (γ) blend came at control step 2, 3 or 4, with the robot less than 0.2 m from the start; only the first action is executed, and the next updates replan away from the blocker.
- λ changes the side and the cost instead ([results/e3_lambda.png](results/e3_lambda.png)). From λ = 0.01 to 100, (γ)'s share of episodes passing left rises from 61.0% to 98.1%, above the policy's own 82.7%, while (α) stays at 50.0-54.3%. At λ = 100, (α) times out in 25.7% of the episodes and its cost of successes is 2415.6, against 1056.6 at λ = 1; (γ)'s rises from 988.0 to 1166.2. Keeping only the cheapest sample and refining it (pick and refine) removes every blend but costs 5.4 ± 1.1 more than (γ) at λ = 1.

### E4: time per method

Median time per control step on one CPU thread, against the success and cost on the 200 test scenes; (α) goes up to N = 8192.

<p align="center"><img src="results/e4_pareto.png" width="860" alt="E4: success and cost against milliseconds per control step"></p>

- Who wins: at 2 ms it is about a tie (best (γ) − (α), paired: −13.1 ± 11.8). At 5, 10 and 20 ms (γ) with N = 256 and 5 Euler steps (4.93 ms) is cheaper than the largest (α) that fits, by 30.8 ± 4.2, 22.7 ± 4.5 and 22.7 ± 4.5. At 20 ms the expert (14.2 ms) also fits and has the lowest mean cost, with 99.0% success.
- Where (γ)'s time goes: the policy takes 74% of the step at N = 64 and 83% at N = 256 with 10 Euler steps ([results/e4_phases.png](results/e4_phases.png)), while (α) spends 87-92% on rollouts and their cost. (γ) with N = 64 and 10 steps matches (α) with N = 1024 but takes 3.78 against 2.73 ms.
- Fewer Euler steps: at N = 256, 5 steps instead of 10 cut the time from 8.21 to 4.93 ms at the same cost (+1.1 ± 5.7, paired); 2 steps take 2.98 ms and cost 16.3 ± 6.3 more, still 24.4 ± 4.0 less than (α) with N = 1024 (2.73 ms).

### E5: annealed MPPI

Can a better sampler without learning replace the policy? (δ) splits the same N rollouts over I updates per control step, each around the previous result and with less noise (Xue et al. 2024); (ε) also draws half of the first update's samples from the policy.

<p align="center"><img src="results/e5_dial.png" width="860" alt="E5: paired cost at equal N, cost against time, and success on shifted scenes"></p>

- Learning or annealing at equal N: learning. With N = 64, (γ) is cheaper than (α) by 113.3 ± 15.6 and (δ) with I = 2 by 35.5 ± 9.9; with N = 256, by 77.7 ± 7.4 and 34.1 ± 6.4 (paired). Two updates with constant noise do about as well as (δ), so its gain comes mostly from iterating. Combining both does not add up: (ε) costs 30.5 ± 8.8 more than (γ) at N = 64 and collides in 5 of 200 scenes, (γ) in none.
- At equal time the advantage of learning mostly disappears, because Gaussian samples are cheap. Near 5 ms, (γ) with N = 256 and 5 Euler steps is cheaper than (δ) with N = 1024 and I = 4 by only 15.1 ± 10.7. With N = 4096 and I = 4 (10.98 ms), (δ) is cheaper than (γ) with N = 256 (8.21 ms) by 15.2 ± 6.4 and level with the expert (14.2 ms; −3.2 ± 5.2), with 99.0% success against 100% for (γ).
- On the rotated scenes with N = 64 and I = 2, (δ) succeeds on 99.5% and (ε) on 98.5%, against 96.5% for (γ), whose failures include 2 stalls near the goal; neither (δ) nor (ε) times out. The 95% intervals of (γ) and (ε) overlap. (ε) keeps (γ)'s cost there (+1.8 ± 18.5), and (δ) costs 24.4 ± 10.2 more than (γ).

### E6: a harder problem

The robot is now a unicycle that cannot stop (1-2 m/s, turning radius 1-2 m), and a wall with one or two gaps of 0.6-0.8 m separates it from the goal. The goal cost uses the length of the shortest path around the obstacles, the policy is trained on 989 expert episodes of this problem, and the results are on 200 new test scenes.

<p align="center"><img src="results/e6_unicycle.png" width="860" alt="E6: success against N on both problems, and against time per step on the unicycle"></p>

<table>
  <tr>
    <td align="center" width="50%"><img src="results/e6/replay/alpha_N64_40002.gif" width="340" alt="Gaussian MPPI on gap scene 40002"><br>(α) seed 40002, N = 64: drives past the gap and times out after 200 steps.</td>
    <td align="center" width="50%"><img src="results/e6/replay/gamma_N64_40002.gif" width="340" alt="Guided MPPI on gap scene 40002"><br>(γ) seed 40002, N = 64: turns through the gap and reaches the goal in 99 steps.</td>
  </tr>
</table>

- Success against N: on the double integrator (γ) never succeeds more often than (α) (90.5% against 96.0% at N = 8, both 100% at N = 64). On the unicycle it does at every N from 4 to 256: 68.5% against 46.0% at N = 4, and 99.0% against 91.0% at N = 64, where 17 scenes are solved only by (γ) and 1 only by (α).
- How (α) fails: at N = 4 it hits the world border (54 of 108 failures) or the wall (45). At N = 64 it no longer hits the wall, and 14 of its 18 failures are timeouts. In the GIF it slows down beside the gap, but none of its 64 samples turns through it; the policy proposes that turn to (γ).
- (δ) with 2 iterations stays below (γ) at every N from 4 to 256: 20.0% at N = 4, 91.0% at 64 and 94.0% at 256. It is worse than (α) at N = 4 and 8 and close to it from N = 16 on. With N = 1024 and 4 iterations it reaches 97.0% in 9.07 ms, against 99.0% in 4.88 ms for (γ) with N = 64, a difference of 4 scenes.
- With the straight-line distance as goal cost, the wall is a local minimum: at N = 64, (α) falls from 91.0% to 50.5% and (γ) from 99.0% to 86.5%. The policy was not retrained and its observation still holds the direction of the shortest path, so this does not show (γ) working without that information.

#### If samples were expensive

<p align="center"><img src="results/e6_sample_cost.png" width="700" alt="E6: samples that fit in 100 ms and their success rate against an assumed cost per sample"></p>

The success rates and the time a step takes besides its rollouts are measured in E6; the cost per sample is assumed, and so is that a step's rollouts take N times this cost and that success depends only on N. Within a control period of 100 ms, (γ) then keeps at least 90% success up to 6.1 ms per sample (N = 16) and (α) up to 1.6 ms (N = 64).

## Findings and limitations

- The policy alone fails even on scenes like its training data: 13.5% success for (β) and 23.0% for BC on the test scenes, nearly all collisions around steps 14-21 at about 3.6 m/s, and the same on training scenes. Small action errors compound (Ross et al. 2011); inside MPPI the same policy succeeds on all 200 test scenes.
- Guided MPPI needs 2.6-4.8 times the CPU time per step of Gaussian MPPI at the same N (3.2-9.9 times on one thread), because every policy sample is a 10-step Euler integration. At equal time it only ties with Gaussian MPPI at N = 64 (3.78 ms) and is cheaper from N = 128 on (5.22 ms), even than (α) with N = 8192 (21.1 ms, by 11.1 ± 5.0); with 2 Euler steps the advantage starts at about 3 ms (E4). On the unicycle the factor is 2.2-4.2 (one thread, N = 4 to 256), and at equal time the lead in success is too small to call: 99.0% for (γ) with N = 64 (4.88 ms) against 97.0% for (α) with N = 1024 (4.78 ms), 5 scenes against 1 (E6).
- At very small N the policy can mislead the controller on the double integrator: with N = 8, (γ) succeeds on 90.5% of the test scenes against 96.0% for (α). In scene 10011 the policy's chunks build up speed (3.6 m/s at the impact, against at most 2.4 m/s for (α)) until, from step 20, none of the 8 samples is collision-free. Such an N also saves little time, 2.46 ms against 3.78 ms at N = 64 (E4). On the unicycle the policy helps most at small N: 83.0% against 65.5% at N = 8 (E6).
- Learning or annealing: at equal samples learning wins, in cost in E5 (113.3 ± 15.6 cheaper than (α) at N = 64, against 35.5 ± 9.9 for (δ)) and in success in E6 (99.0% against 91.0%). At equal time the lead mostly disappears in E5 (15.1 ± 10.7 near 5 ms); in E6 it holds near 3.6 ms (98.5% for (γ) with N = 64 and 5 Euler steps, 94.0% for (δ) with N = 256) and is too small to call near 9 ms (98.5% against 97.0%).
- The cost per sample in E6 is a projection, not a measurement: no expensive simulator was run, batching is ignored, and the 90% limits rest on N in powers of 2 with intervals that include 90%.
- (γ) can stall near the goal on shifted scenes: in rotated scene 10032 the robot stops 0.343 m from the goal (success radius 0.3 m) from step 44 on. The policy chunks propose to hold still, take 95% of the weight and differ in cost by about 0.5-0.9, below λ = 1; (α) succeeds on the same scene in 54 steps.
- With flat weights (λ = 10 and 100) (γ) follows the majority of the policy's chunks rather than the cheaper side (94.8% and 98.1% left passes in E3), and pick and refine, which avoids averaging, costs more than (γ) (+5.4 ± 1.1 with 1 refinement iteration, +6.0 ± 1.1 with 2).

## Built on

| Paper | What this project takes from it |
|---|---|
| Williams et al. 2018 | The MPPI update and its information-theoretic derivation |
| Lipman et al. 2023 | Conditional flow matching with straight paths from noise to data |
| Chi et al. 2023 | Action chunks and multimodal generative policies |
| Ross et al. 2011 | Distribution shift and compounding errors in imitation learning |
| Kusumoto et al. 2019, Le et al. 2026 | Learned proposals for MPPI, the closest related work |
| Xue et al. 2024 | MPPI as one denoising step, and annealing |
| Li & Chen 2025 | MPPI as smoothed gradient ascent |

## Quick start

Python 3.10 is required; PyTorch is installed as the CPU build.

Ubuntu:

```bash
/usr/bin/python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows:

```bat
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Then, from the repository root with the environment active, in this order (times on the reference machine, CPU only):

| Step | Command | Run time |
|---|---|---|
| Demonstrations (`data/demos.npz`) | `python collect_data.py` | about 7.8 min |
| Flow-matching policy (`checkpoints/flow.pt`) | `python flow_policy.py` | about 1.9 min |
| Expert on the test scenes | `python evaluate.py --controller expert` | - |
| Policy alone on the test scenes | `python evaluate.py --controller beta` | - |
| E1, Gaussian MPPI | `python experiments/e1_samples.py` | about 2 min |
| E1, guided MPPI | `python experiments/e1_samples.py --controllers gamma` | about 6 min |
| E2 | `python experiments/e2_ood.py` | about 9 min |
| E3 | `python experiments/e3_modes.py` | about 7.5 min |
| E4, times (idle machine) | `python experiments/e4_timing.py` | about 4 min |
| E4, fewer Euler steps | `python experiments/e4_timing.py --euler` | about 2.7 min |
| E4, large N for Gaussian MPPI | `python evaluate.py --N 2048`, then with `--N 4096` and `--N 8192` | - |
| E4, comparison and figures | `python experiments/e4_timing.py --report` | a few seconds |
| E5 | `python experiments/e5_dial.py` | - |
| E6, demonstrations (`data/demos_unicycle.npz`) | `python collect_data.py --env unicycle` | roughly 20 min (estimated) |
| E6, policy (`checkpoints/flow_unicycle.pt`) | `python flow_policy.py --env unicycle` | about 1.9 min |
| E6 | `python experiments/e6_unicycle.py` | roughly 30 min (estimated) |
| E6, times (idle machine) | `python experiments/e6_unicycle.py --timing` | about 4.3 min |
| E6, figure | `python experiments/e6_unicycle.py --plot-only` | about 6 s |
| E6, replays | `python experiments/e6_unicycle.py --gifs` | about 2.3 min |
| E6, straight-line goal cost | `python experiments/e6_unicycle.py --plain` | roughly 7 min (estimated) |
| E6, projection for expensive samples | `python experiments/e6_sample_cost.py` | about 3 s |

Every script, option, seed range and output file, and the order that reproduces every result in `results/`, are in [instructions.md](instructions.md).

## Repository layout

```text
env.py               scenes, dynamics, collision check, seed ranges, plot style
env_unicycle.py      unicycle with a minimum speed and scenes with a wall and narrow gaps
cost.py              shared step and trajectory cost
mppi.py              Gaussian MPPI and the expert configuration
obs.py               observation of the learned policies (18 numbers, 17 for the unicycle)
collect_data.py      expert demonstrations -> data/demos.npz, data/demos_unicycle.npz
flow_policy.py       conditional flow matching: network, training, FlowPolicy
bc_mse.py            behavior-cloning baseline (MSE)
controllers.py       controller interface and the factories of alpha to epsilon, BC and the expert
evaluate.py          test-set evaluation and episode replays
experiments/         e1_samples.py, e2_ood.py, e3_modes.py, e4_timing.py, e5_dial.py,
                     e6_unicycle.py, e6_sample_cost.py
results/             figures, GIFs and CSV files
instructions.md      every script, option, seed range and output file
requirements.txt     Python dependencies
data/, checkpoints/  generated by the scripts, not in the repository
```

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
