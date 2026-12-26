# Diffusion-Guided MPPI

A sampling-based controller (MPPI) that takes half of its samples from a learned flow-matching policy, so that a few good samples do the work of many random ones.

Course project, Learning-Based Control, School of ECE, NTUA, 2026-27 · Nikolas Fragkos

<table>
  <tr>
    <td align="center" width="50%"><img src="results/replay/beta_10000.gif" width="380" alt="Policy alone collides"><br>Policy alone: collides after 11 steps.</td>
    <td align="center" width="50%"><img src="results/replay/gamma_N256_10000.gif" width="380" alt="Guided MPPI reaches the goal"><br>Inside MPPI (N = 256): reaches the goal in 54 steps.</td>
  </tr>
</table>

The same policy collides on its own and reaches the goal inside MPPI.

## Highlights

- **Double integrator:** 64 samples with the policy match the cost of 1024 without it (1218.9 ± 23.8 and 1223.2 ± 18.6).
- **On a harder problem**, a unicycle, 16 samples with the policy reach the success rate that takes 64 without it (91.5% and 91.0%), and 64 samples reach 99.0%, on 200 unseen scenes.
- **Planning is needed too:** the policy alone solves only 13.5% of the double-integrator and 23.0% of the unicycle test scenes.
- **The price:** sampling the policy takes time, so with a simulator this cheap the lead at equal time is small.

## The idea

MPPI (Williams et al. 2018) plans by sampling. At every control step it draws N control sequences of 16 steps, simulates each one and scores it with a cost $S$: distance to the goal, control effort and collisions. The new plan is the weighted average of the samples $V_k$:

$$w_k = \frac{\exp(-S_k/\lambda)}{\sum_j \exp(-S_j/\lambda)}, \qquad U \leftarrow \sum_k w_k V_k .$$

The robot executes the first action and plans again. Normally the samples are Gaussian noise around the previous plan, which ignores the obstacles, so most get almost no weight.

Here a flow-matching policy, trained on demonstrations from an expensive MPPI expert, proposes half of the samples. Flow matching is a close relative of diffusion models, hence the project's name. The cost still sets the weights, so bad proposals are filtered out. With the sampling distribution as the base of the update, no density of the policy is needed, and the target is

$$q^*(V) \;\propto\; \pi_\theta(V \mid o)\, \exp\big(-S(V)/\lambda\big)$$

where the policy $\pi_\theta$ proposes $V$ for the observation $o$. In guided MPPI, a half-and-half mixture of policy and Gaussian takes the place of $\pi_\theta$.

```mermaid
flowchart LR
    A["Expert MPPI<br/>2048 samples × 3 iterations"] --> B["Demonstrations<br/>995 episodes<br/>44966 (observation, 16-step chunk) pairs"]
    B --> C["Flow-matching policy<br/>observation → 16-step chunk"]
    C --> D["Guided MPPI<br/>K = round(0.5 N) policy chunks<br/>+ N − K Gaussian samples"]
    D --> E["Cost-weighted average<br/>w ∝ exp(−S/λ)"]
    E --> F["Execute the first action,<br/>replan"]
    F -->|"next state"| D
```

## Two problems

The double integrator is the main problem (E1 to E5); E6 extends the study to a harder one, the unicycle, with new expert data and a retrained policy.

| | Double integrator (main) | Unicycle (extension) |
|---|---|---|
| Robot | A point mass that accelerates in any direction | Steers like a car at 1-2 m/s and cannot stop |
| Scenes | 3-5 round obstacles, one in the way | A wall with one or two gaps of 0.6-0.8 m, and 2-3 round obstacles |
| Why it is hard | It has to pick a side and brake in time | It has to turn into the gap in time; after a miss it must drive around |

<p align="center"><img src="results/e6_scenes.png" width="860" alt="Four unicycle scenes"></p>

Unicycle scenes with paths of Gaussian MPPI. Thin lines: shortest path length to the goal, used in the cost instead of the straight-line distance.

## Why a generative policy

<p align="center"><img src="results/modes_symmetric.png" width="640" alt="Flow policy against behavior cloning"></p>

On a mirror-symmetric scene, 46 of 50 flow-policy proposals take one side of the obstacle and 4 the other, so both ways survive (a). A network trained with a mean-squared error averages them and hits the obstacle after 19 steps (b).

## Results

(α) Gaussian MPPI, (β) policy alone, (γ) guided MPPI with half of its samples from the policy, (δ) annealed MPPI, which splits its samples over I updates with decreasing noise, (ε) annealed MPPI with policy samples.

| Controller | Double integrator: success | Mean cost | ms | Unicycle: success | ms |
|---|---|---|---|---|---|
| (α) N = 64 | 100% | 1332.2 ± 20.1 | 0.87 | 91.0% | 1.67 |
| (α) N = 1024 | 100% | 1223.2 ± 18.6 | 2.73 | 97.0% | 4.78 |
| (β) | 13.5% | - | 1.19 | 23.0% | 1.45 |
| (δ) N = 64, I = 2 | 100% | 1296.8 ± 21.4 | 1.60 | 91.0% | 3.11 |
| (γ) N = 64 | 100% | 1218.9 ± 23.8 | 3.78 | 99.0% | 4.88 |
| Expert (2048 samples × 3 updates) | 99.0% | 1164.9 ± 18.3 | 14.22 | 98.5% | 24.46 |

200 test scenes per problem, never used for tuning; median ms per control step on one thread of an AMD Ryzen 5 5500U; cost sums squared distance to the goal, control effort and a penalty close to obstacles, averaged over successes (± standard error).

### Main problem: double integrator

#### E1: 64 samples with the policy match 1024 without it

<p align="center"><img src="results/e1_samples.png" width="860" alt="E1: success, cost and time against samples"></p>

- (γ) with N = 64 costs as much as (α) with N = 1024 (paired difference −4.3 ± 14.6), and both solve every scene.
- At equal N, (γ) is cheaper at every N we ran, by 77.7 ± 7.4 at N = 256.

[Details](instructions.md#python-experimentse1_samplespy)

#### E2: guided MPPI holds up when the scenes change

<p align="center"><img src="results/e2_ood.png" width="860" alt="E2: results on changed scenes"></p>

- With more or larger obstacles, or a rotated scene, (γ) solves at least 96.5%, the policy alone at most 5.5%.
- (γ) stays cheaper than (α) in all three cases. Its policy samples get less weight, so the Gaussian ones do more of the work.

[Details](instructions.md#python-experimentse2_oodpy)

#### E3: averaging two ways around an obstacle caused no collision

<p align="center"><img src="results/e3_averaging.png" width="860" alt="E3: averaging samples on both sides"></p>

- The weighted average can mix samples from both sides into a plan through the obstacle, as in (a). This happened in 14 of 1050 episodes of (γ).
- None of the 2520 episodes of E3 collided: the robot executes only the first action, and later updates steer away.

[Details](instructions.md#python-experimentse3_modespy)

#### E4: at equal time the lead is small

<p align="center"><img src="results/e4_pareto.png" width="860" alt="E4: success and cost against time"></p>

- Within 5 ms per step, the best (γ) is 30.8 ± 4.2 cheaper than the largest (α) that fits, about 2.5%. At 2 ms the difference is too small to call.
- Most of (γ)'s time goes to the policy. At N = 256, halving its integration steps cuts a control step from 8.2 to 4.9 ms with no measurable change in cost.

[Details](instructions.md#python-experimentse4_timingpy)

#### E5: annealing helps, the policy helps more

<p align="center"><img src="results/e5_dial.png" width="860" alt="E5: annealed MPPI against guided MPPI"></p>

- With N = 64, (δ) is 35.5 ± 9.9 cheaper than (α) and (γ) is 113.3 ± 15.6 cheaper. Using both, as (ε) does, is no better than (γ).
- At equal time most of this lead disappears: near 5 ms, (γ) is only 15.1 ± 10.7 cheaper than (δ).

[Details](instructions.md#python-experimentse5_dialpy)

### Extension: a harder problem

#### E6: the policy raises the success rate

<p align="center"><img src="results/e6_unicycle.png" width="860" alt="E6: success on both problems"></p>

<table>
  <tr>
    <td align="center" width="50%"><img src="results/e6/replay/alpha_N64_40002.gif" width="380" alt="Gaussian MPPI misses the gap"><br>(α), 64 samples: misses the gap and runs out of time.</td>
    <td align="center" width="50%"><img src="results/e6/replay/gamma_N64_40002.gif" width="380" alt="Guided MPPI passes the gap"><br>(γ), 64 samples: reaches the goal in 99 steps.</td>
  </tr>
</table>

- (γ) succeeds more often than (α) at every N up to 64, where it is 99.0% against 91.0%. Beyond that the confidence intervals overlap.
- At N = 64, 14 of (α)'s 18 failures are timeouts, like the one above. (δ) solves no more scenes than (α) there.

[Details](instructions.md#python-experimentse6_unicyclepy)

#### If samples were expensive

<p align="center"><img src="results/e6_sample_cost.png" width="700" alt="Success against assumed cost per sample"></p>

Measured: the success rates and the time a step spends outside simulation; assumed: the cost per sample, and simulation time proportional to N. Within 100 ms per step, (γ) would then keep 90% success up to 6.1 ms per sample and (α) up to 1.6 ms ([details](instructions.md#python-experimentse6_sample_costpy)).

## Limitations

- **Equal time:** samples are cheap here, so (α) can afford more; within 5 ms, (γ) is only about 2.5% cheaper on the double integrator. On the unicycle, (γ) at N = 64 takes as long as (α) at N = 1024, and their success intervals overlap.
- **Very few samples:** with N = 8 on the double integrator, (γ) solves 90.5% and (α) 96.0%. The intervals overlap, but 17 scenes are solved only by (α) and 6 only by (γ).
- **Stalls:** on 2 of 200 rotated scenes, (γ) stops near the goal and times out; (α) succeeds.
- **A weak policy:** alone, it fails on most scenes: small errors lead it to states not seen in training.
- **Cost per sample:** the limits of 6.1 and 1.6 ms are a projection, not a measurement. They ignore the time that batching saves.

## Quick start

Requires Python 3.10; runs on the CPU.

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

Then, from the repository root:

| Step | Command | Run time |
|---|---|---|
| Data | `python collect_data.py` | 7.8 min |
| Policy | `python flow_policy.py` | 1.9 min |
| E1 | `python experiments/e1_samples.py` | 8 min |
| E2 | `python experiments/e2_ood.py` | 9 min |
| E3 | `python experiments/e3_modes.py` | 7.5 min |
| E4 (idle machine) | `python experiments/e4_timing.py` | 4 min |
| E5 | `python experiments/e5_dial.py` | - |
| E6, data | `python collect_data.py --env unicycle` | ~20 min (estimated) |
| E6, policy | `python flow_policy.py --env unicycle` | 1.9 min |
| E6 | `python experiments/e6_unicycle.py` | ~30 min (estimated) |

Full order: [Reproducing every result](instructions.md#reproducing-every-result). Every script and option: [instructions.md](instructions.md).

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

- Williams et al., "Information Theoretic Model Predictive Control", IEEE T-RO, 2018: the MPPI update.
- Lipman et al., "Flow Matching for Generative Modeling", ICLR 2023: training on straight paths from noise to data.
- Chi et al., "Diffusion Policy", RSS 2023: action chunks and multimodal policies.
- Ross et al., "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning", AISTATS 2011: why a policy's errors add up.
- Kusumoto et al., "Informed Information Theoretic Model Predictive Control", ICRA 2019, and Le et al., "Toward Single-Step MPPI via Differentiable Predictive Control", arXiv:2604.01539, 2026: learned proposals for MPPI.
- Xue et al., "Full-Order Sampling-Based MPC for Torque-Level Locomotion Control via Diffusion-Style Annealing", arXiv:2409.15610, 2024: the noise schedule of (δ) and (ε).
- Li and Chen, "Unifying Model Predictive Path Integral Control, Reinforcement Learning, and Diffusion Models for Optimal Control and Planning", arXiv:2502.20476, 2025: MPPI as smoothed gradient ascent.
- Wilson, "Probable Inference, the Law of Succession, and Statistical Inference", JASA, 1927: the intervals of the success rates.
