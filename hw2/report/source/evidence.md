# Evidence for the RL HW2 report

Everything below was computed from files that already exist on disk. No training was rerun.
Reproduce the tables with `python -I make_evidence.py <report_figs>` (numbers) and `python -I make_figs.py <report_figs> <out>` (zoom figures).
Source project: `/home/zxc29051617/RL_hw2/RL_hw2` (nested), results in `/home/zxc29051617/RL_hw2/RL_hw2/report_figs`.

## 1. Experiments that actually exist

| Experiment | Script / command | Saved data | Figures | wandb run |
|---|---|---|---|---|
| Q1: MC vs TD(0) prediction, 50 seeds | `experiments.py prediction` | `report_figs/prediction_stats.npz` (gt, mc_bias, mc_var, td_bias, td_var; per-seed values were NOT saved) | `prediction_bias.png`, `prediction_variance.png`, `prediction_vs_gt.png` (the last one was plotted from the npz afterwards) | `prediction_bias_variance` (id cyib5sxx), `prediction_vs_gt` (id uf2451cz) |
| Q2/Q3: MC control, eps 0.1-0.4 | `experiments.py control` | `report_figs/MC_curves.npz` | `MC_return.png`, `MC_loss.png` | `control_MC` (id fchyn2sp) |
| Q2/Q3: SARSA, eps 0.1-0.4 | same | `report_figs/SARSA_curves.npz` | `SARSA_return.png`, `SARSA_loss.png` | `control_SARSA` (id qqd0kqai) |
| Q2/Q3: Q-Learning, eps 0.1-0.4 | same | `report_figs/Q-Learning_curves.npz` | `Q-Learning_return.png`, `Q-Learning_loss.png` | `control_Q-Learning` (id prlty0pk) |

wandb project: https://wandb.ai/r13945041-national-taiwan-university/rl-hw2 . Log: `RL_hw2/control.log`.
Native W&B charts for the report (added later, built only from the saved NPZ files): run `report_figures` (id mhvbrekr), see section 8.
Also exists (not used in the report): `main.py` output pictures of the sample runs in `RL_hw2/sample_solutions/` (given by the course; our implementation matched them, see section 7).

## 2. Exact configuration

Common (from `main.py` constants, copied in `experiments.py`): step reward -0.1, goal reward +1.0, trap reward -1.0, discount 0.9, learning rate 0.01, `maze.txt` (7x8 grid, 22 non-wall states, goal = state 21, trap = state 16).

Prediction (Q1):
- Seeds: `seed` in `range(50)` = 0..49 passed to the algorithm constructor (`MonteCarloPrediction(..., seed=seed)`, `TDPrediction(..., seed=seed)`); the GridWorld `env_seed` stays at its default 0 (irrelevant: `init_pos=[0]`, so every episode starts in state 0).
- 300 episodes per run (`MAX_EPISODE`), uniform random policy (`policy=None`), TD(0) learning rate 0.01.
- GT: `sample_solutions/prediction_GT.npy` (given with the assignment, 22 values).
- Bias = mean_i(V_i) - GT; variance = mean_i((V_i - mean)^2) with 1/n, n = 50.

Control (Q2/Q3):
- eps in {0.1, 0.2, 0.3, 0.4}, **one run per (algorithm, eps)** with the default agent seed 1 and default env_seed 0; GridWorld created with `init_pos=None`, so each episode starts in a uniformly random state out of all 22 states (terminal states included).
- Episodes: MC 100000, SARSA 100000, Q-Learning 50000. (`main.py` uses 512000 / 512000 / 50000; the report experiments used fewer for MC and SARSA.)
- Q-Learning: buffer 10000, update frequency 200, sample batch size 500 (sampled with replacement via `self.rng.integers`).
- wandb logging: `run.log` every 100 episodes (`log_every=100`) of the saved rolling curves, i.e. 1000 points for MC/SARSA and 500 for Q-Learning; no EMA smoothing was applied.

## 3. Metric and loss definitions (from `algorithms.py`)

- Episode return: undiscounted sum of all rewards of the episode (every step -0.1, plus the +1/-1 terminal reward received on the step taken in the terminal state). Stored per episode in `return_history`.
- Learning curve: rolling mean over episodes m-9..m (fewer at the start; computed by `rolling_mean` in `experiments.py`). The saved `*_curves.npz` arrays already contain the rolling means; the raw per-episode values were NOT saved.
- MC loss: in `policy_evaluation`, backward over the episode, `loss = G - Q[s,a]` computed with the current Q right before each every-visit update; per-episode value = mean of |loss| over the episode's steps.
- SARSA loss: `policy_eval_improve` returns |td_target - Q[s,a]| with `td_target = r` if done else `r + gamma*Q[s2,a2]`; the update of a transition is executed one iteration late (after A' is sampled); per-episode value = mean over the episode's updates. The update of the very last transition of the run is never executed, so the SARSA loss arrays have 99999 entries instead of 100000.
- Q-Learning loss: for every transition actually taken, |r + gamma*max Q[s2] - Q[s,a]| (target = r if done) evaluated with the current Q before that step's replay update (not the replay batch); per-episode value = mean over the episode's steps.
- Loss curve: rolling mean (window 10) of the per-episode mean absolute loss.
- Terminal-state convention (from `gridworld.py`): entering the goal/trap gives the step reward -0.1; the +1/-1 reward is returned by the *next* `step` call taken in the terminal state, which also returns done=True and the first state of the next episode. Hence V_GT(goal)=+1, V_GT(trap)=-1 (matches `prediction_GT.npy`), and TD(0)/SARSA/Q-Learning drop the bootstrap term on that done step.
- Environment is deterministic (next state and rewards); the only random element of an episode is its start state.

## 4. Numerical summaries

## Q1 per-state table (n=50 seeds, variance uses 1/n)
| state | GT | MC bias | TD bias | MC var | TD var | MC bias z=bias/sqrt(var/50) |
|---|---|---|---|---|---|---|
| 0 | -0.9897 | -0.0010 | +0.0329 | 0.000004 | 0.000033 | -3.22 |
| 1 | -0.9885 | -0.0007 | +0.0354 | 0.000007 | 0.000040 | -1.78 |
| 2 | -0.9826 | -0.0000 | +0.0442 | 0.000018 | 0.000062 | -0.04 |
| 3 | -0.9903 | -0.0007 | +0.0374 | 0.000009 | 0.000068 | -1.69 |
| 4 | -0.9941 | -0.0007 | +0.0343 | 0.000007 | 0.000078 | -1.76 |
| 5 | -0.9956 | -0.0011 | +0.0331 | 0.000003 | 0.000090 | -4.29 |
| 6 | -0.9866 | -0.0008 | +0.0369 | 0.000012 | 0.000041 | -1.72 |
| 7 | -0.9615 | +0.0006 | +0.0651 | 0.000059 | 0.000094 | +0.51 |
| 8 | -0.9778 | -0.0005 | +0.0480 | 0.000027 | 0.000061 | -0.65 |
| 9 | -0.9595 | +0.0003 | +0.0667 | 0.000053 | 0.000094 | +0.34 |
| 10 | -0.9235 | +0.0011 | +0.0934 | 0.000124 | 0.000156 | +0.71 |
| 11 | -0.8538 | +0.0011 | +0.0847 | 0.000344 | 0.000280 | +0.42 |
| 12 | -0.7192 | +0.0059 | +0.0691 | 0.000988 | 0.000479 | +1.33 |
| 13 | -0.4600 | +0.0139 | +0.0228 | 0.001961 | 0.000866 | +2.22 |
| 14 | -0.8856 | +0.0022 | +0.1673 | 0.000350 | 0.000309 | +0.82 |
| 15 | 0.0391 | +0.0149 | -0.0699 | 0.003583 | 0.001227 | +1.75 |
| 16 | -1.0000 | +0.0000 | +0.3358 | 0.000000 | 0.000886 | +nan |
| 17 | -0.9169 | +0.0032 | +0.4083 | 0.000402 | 0.000770 | +1.14 |
| 18 | -0.7970 | +0.0026 | +0.2490 | 0.000939 | 0.000469 | +0.61 |
| 19 | -0.4982 | +0.0045 | +0.1427 | 0.003173 | 0.000918 | +0.57 |
| 20 | 0.0235 | -0.0023 | -0.0385 | 0.005613 | 0.001154 | -0.22 |
| 21 | 1.0000 | +0.0000 | -0.1472 | 0.000000 | 0.000174 | +nan |

mean|bias| MC=0.00264 TD=0.10285; mean var MC=0.000804 TD=0.000379
max|bias| MC=0.01485@15 TD=0.40834@17; max var MC=0.005613@20 TD=0.001227@15
states with MC var > TD var: [11, 12, 13, 14, 15, 18, 19, 20]
states with TD var > MC var: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17, 21]
TD bias sign positive in states 0-6: True, range 0.0329..0.0442
TD bias > 0 in 19 of 22 states; negative in [15, 20, 21]
TD terminal state 21 (goal): mean est=0.8528; if V=+-(1-(1-0.01)^k) then k~191 updates
TD terminal state 16 (trap): mean est=-0.6642; if V=+-(1-(1-0.01)^k) then k~109 updates

## Q2 learning curve (rolling-10 undiscounted return): mean of the saved rolling-10 curve over episode windows
| algo | eps | n_ep | min | ep 0-99 | ep 100-999 | ep 1000-9999 | last 10000 (mean +- std of ten 1000-ep block means) |
|---|---|---|---|---|---|---|---|
| MC | 0.1 | 100000 | -142219.5750 | -7992.3515 | 0.2226 | 0.3702 | 0.3603 +- 0.0087 |
| MC | 0.2 | 100000 | -18726.7000 | -762.1304 | 0.2233 | 0.2760 | 0.2906 +- 0.0103 |
| MC | 0.3 | 100000 | -46.6000 | -4.0746 | 0.1677 | 0.2030 | 0.1979 +- 0.0092 |
| MC | 0.4 | 100000 | -1974.2333 | -97.2207 | 0.0210 | 0.0857 | 0.0739 +- 0.0194 |
| SARSA | 0.1 | 100000 | -10.6222 | -5.4204 | -0.8920 | 0.3525 | 0.3597 +- 0.0082 |
| SARSA | 0.2 | 100000 | -11.5889 | -5.4706 | -1.0177 | 0.2719 | 0.2902 +- 0.0116 |
| SARSA | 0.3 | 100000 | -10.8111 | -5.5718 | -1.1484 | 0.1587 | 0.1982 +- 0.0099 |
| SARSA | 0.4 | 100000 | -10.1222 | -5.6523 | -1.3246 | 0.0145 | 0.0784 +- 0.0115 |
| Q-Learning | 0.1 | 50000 | -57.5000 | -10.1267 | -0.8304 | 0.3708 | 0.3618 +- 0.0144 |
| Q-Learning | 0.2 | 50000 | -31.4000 | -7.7085 | -0.3117 | 0.3020 | 0.2869 +- 0.0185 |
| Q-Learning | 0.3 | 50000 | -21.7889 | -6.8885 | -0.2087 | 0.2031 | 0.1847 +- 0.0190 |
| Q-Learning | 0.4 | 50000 | -22.8111 | -5.6474 | -0.4633 | 0.0709 | 0.0556 +- 0.0225 |

## Q3 loss curve (rolling-10 mean |estimation loss|): mean of the saved rolling-10 curve over episode windows
| algo | eps | n_ep | min | ep 0-99 | ep 100-999 | ep 1000-9999 | last 10000 (mean +- std of ten 1000-ep block means) |
|---|---|---|---|---|---|---|---|
| MC | 0.1 | 100000 | 0.00180 | 0.56533 | 0.25059 | 0.07893 | 0.03142 +- 0.00186 |
| MC | 0.2 | 100000 | 0.00351 | 0.49321 | 0.24636 | 0.10084 | 0.05325 +- 0.00212 |
| MC | 0.3 | 100000 | 0.01216 | 0.54996 | 0.22403 | 0.10859 | 0.07531 +- 0.00329 |
| MC | 0.4 | 100000 | 0.01031 | 0.46222 | 0.24985 | 0.13215 | 0.10033 +- 0.00532 |
| SARSA | 0.1 | 99999 | 0.00252 | 0.22566 | 0.16083 | 0.06884 | 0.01406 +- 0.00066 |
| SARSA | 0.2 | 99999 | 0.00581 | 0.22950 | 0.17522 | 0.08007 | 0.02795 +- 0.00076 |
| SARSA | 0.3 | 99999 | 0.00485 | 0.22385 | 0.17808 | 0.08712 | 0.04301 +- 0.00085 |
| SARSA | 0.4 | 99999 | 0.01394 | 0.22634 | 0.17937 | 0.09459 | 0.05836 +- 0.00126 |
| Q-Learning | 0.1 | 50000 | 0.00000 | 0.25261 | 0.13286 | 0.02394 | 0.00032 +- 0.00011 |
| Q-Learning | 0.2 | 50000 | 0.00000 | 0.25332 | 0.16658 | 0.02252 | 0.00007 +- 0.00002 |
| Q-Learning | 0.3 | 50000 | 0.00000 | 0.24653 | 0.16881 | 0.02087 | 0.00000 +- 0.00000 |
| Q-Learning | 0.4 | 50000 | 0.00000 | 0.23354 | 0.16355 | 0.01853 | 0.00000 +- 0.00000 |

## extra: Q-Learning loss, last 10000 episodes, scientific notation
eps=0.1: mean=3.162e-04  max=1.309e-02  episode idx where rolling loss first < 1e-3 and stays <1e-2 afterwards: 3908
eps=0.2: mean=6.548e-05  max=2.012e-03  episode idx where rolling loss first < 1e-3 and stays <1e-2 afterwards: 4366
eps=0.3: mean=2.702e-06  max=6.305e-05  episode idx where rolling loss first < 1e-3 and stays <1e-2 afterwards: 4039
eps=0.4: mean=4.633e-08  max=1.051e-06  episode idx where rolling loss first < 1e-3 and stays <1e-2 afterwards: 3271

## extra: first episode whose rolling-10 return >= 0 (any time)
MC {0.1: 53, 0.2: 58, 0.3: 18, 0.4: 19}
SARSA {0.1: 316, 0.2: 360, 0.3: 360, 0.4: 360}
Q-Learning {0.1: 121, 0.2: 114, 0.3: 144, 0.4: 64}


### 10000-episode block means (printed by `make_figs.py`; SARSA loss has 9 blocks because it has 99999 entries)
```
## 10000-episode block means (loss | return)
MC loss 0.1 0.09925 0.04686 0.03931 0.0348 0.03254 0.03074 0.03196 0.03017 0.03182 0.03142
MC loss 0.2 0.1179 0.07009 0.05747 0.05566 0.05544 0.05396 0.05347 0.05367 0.05456 0.05325
MC loss 0.3 0.1234 0.0858 0.08038 0.07559 0.07666 0.07768 0.07395 0.07532 0.07634 0.07531
MC loss 0.4 0.146 0.1093 0.1038 0.1025 0.1016 0.1005 0.09857 0.1013 0.101 0.1003
MC return 0.1 -79.57 0.362 0.3621 0.359 0.361 0.3649 0.3597 0.3681 0.363 0.3603
MC return 0.2 -7.353 0.2825 0.2926 0.2864 0.2875 0.2929 0.2931 0.2943 0.2901 0.2906
MC return 0.3 0.157 0.1963 0.1946 0.1977 0.1991 0.1956 0.2034 0.206 0.2011 0.1979
MC return 0.4 -0.8932 0.06876 0.07765 0.06295 0.07058 0.07418 0.07831 0.07389 0.07679 0.0739
SARSA loss 0.1 0.07869 0.03135 0.01991 0.01725 0.01565 0.01518 0.01488 0.0149 0.01407
SARSA loss 0.2 0.09013 0.04288 0.03412 0.03075 0.02913 0.02825 0.02754 0.02754 0.02846
SARSA loss 0.3 0.09668 0.05448 0.04748 0.04404 0.04332 0.04275 0.04261 0.0433 0.04328
SARSA loss 0.4 0.1035 0.06646 0.0602 0.05879 0.05934 0.05809 0.05796 0.05877 0.05815
SARSA return 0.1 0.1828 0.3641 0.3664 0.3591 0.3604 0.3609 0.3595 0.3642 0.3652 0.3597
SARSA return 0.2 0.09841 0.2854 0.2831 0.2852 0.2899 0.2891 0.291 0.2958 0.2895 0.2902
SARSA return 0.3 -0.01621 0.1895 0.1908 0.1935 0.1999 0.2033 0.2026 0.2017 0.1972 0.1982
SARSA return 0.4 -0.1627 0.06252 0.0781 0.07501 0.07311 0.08598 0.07723 0.07747 0.08143 0.0784
Q-Learning loss 0.1 0.03603 0.002903 0.001038 0.0004872 0.0003162
Q-Learning loss 0.2 0.0378 0.001849 0.0004442 0.0001395 6.548e-05
Q-Learning loss 0.3 0.03644 0.001018 7.522e-05 1.374e-05 2.702e-06
Q-Learning loss 0.4 0.03373 0.0004909 1.529e-05 6.58e-07 4.633e-08
Q-Learning return 0.1 0.1577 0.3643 0.3648 0.3595 0.3618
Q-Learning return 0.2 0.1667 0.2919 0.2904 0.287 0.2869
Q-Learning return 0.3 0.09514 0.1878 0.1934 0.1825 0.1847
Q-Learning return 0.4 -0.03439 0.06067 0.05795 0.04856 0.0556
```

Additional facts used in the text (from the arrays):
- Rolling return minima: MC -142219.6 (eps 0.1, episode index 3), -18726.7 (0.2, index 1), -46.6 (0.3, index 1), -1974.2 (0.4, index 2); the rolling return is below -20 only up to episode index 16 / 10 / 8 / 11 respectively. SARSA minima -10.6 / -11.6 / -10.8 / -10.1 (index 8); Q-Learning -57.5 / -31.4 / -21.8 / -22.8.
- First 1000-episode block means of the rolling return (eps 0.1/0.2/0.3/0.4): MC -799.0/-76.0/-0.256/-9.70; SARSA -1.345/-1.463/-1.591/-1.757; Q-Learning -1.76/-1.051/-0.877/-0.982. Second block (episodes 1000-1999): MC 0.360/0.266/0.164/0.036; SARSA 0.219/0.104/-0.058/-0.204; Q-Learning 0.327/0.273/0.203/0.045.
- The right panels of `*_return_zoom.png` clip the y-axis to [-0.3, 0.45] (`make_figs.py`), so the first block is off-scale.
- Because of these first MC episodes the y-range of `MC_return.png` is [-142000, 1], so the curves are not readable there; zoom figures were made for the report.
- Rolling-return maxima in the last 10000 episodes are about 0.65-0.84 and minima -0.2 to -0.92 (noise from random start states).

## 5. Required reporting points and where they are covered

- Q1 (12 %): 50 seeds MC and TD(0) via constructor seeds - yes; compare with GT (`prediction_vs_gt.png`, per-state tables above); bias and variance definitions as in the assignment slide (variance with 1/n) - yes; discussion in `q1.tex`.
- Q2 (4 %): learning curves for eps 0.1/0.2/0.3/0.4 on MC, SARSA, Q-Learning; episode index on x, mean return over the last 10 episodes on y, undiscounted - yes (`*_return_zoom.png` made from the saved npz; originals `*_return.png`).
- Q3 (4 %): loss curves, same settings; absolute estimation loss, last-10-episode average, Q-Learning loss from the transitions actually taken with the current Q - yes (`*_loss.png`).
- One figure per algorithm with one curve per eps - yes.
- Plot all figures with Weights & Biases (5 %) - **only partially**, see section 6.

## 6. Missing data / limitations (stated explicitly)

1. **W&B charts now exist (run `report_figures`, section 8), but the report PNGs are still the matplotlib ones.** The native charts have to be opened in the W&B web UI (optionally with EMA smoothing, as the slide suggests) and screenshotted/exported by the student to put W&B-drawn figures into the PDF. Per-chart permalinks could not be obtained (section 8).
2. One run (one seed) per control configuration: no confidence intervals; differences between algorithms at the same eps (e.g. Q-Learning 0.185 vs 0.198 at eps 0.3) cannot be called significant.
3. Raw per-episode returns/losses were not saved (only rolling-10 means); the per-seed values of the 50 prediction runs were not saved either (only mean-based bias and variance).
4. No state-visit counts were recorded, so any claim that some states are rarely visited cannot be verified. (An earlier draft of `q1.tex` said so; it was removed, see section 7.)
5. No greedy-policy evaluation of the control runs and no optimal-return reference value, so Q2 only describes the return of the eps-greedy behaviour policy.
6. MC and SARSA were run for 100000 episodes, not the 512000 used in `main.py`.
7. Explanations of the early MC catastrophic episodes, of Q-Learning's faster early learning, and of why Q-Learning's loss falls with larger eps are hypotheses; no ablation or trace inspection was done. `q2.tex` and `q3.tex` label them as such.

## 7. Corrections made to the earlier `q1.tex`

- Removed the claim that TD(0)'s large bias in states 14 and 16-19 is because they are "far from the start state and visited rarely": it was not measured, and for the terminal states it is contradicted by the data - the TD terminal values imply about 109 trap updates and about 191 goal updates (V = +-(1-(1-0.01)^k) applied to the mean estimates -0.664 and 0.853), which add up to about the 300 episodes (each episode ends with exactly one terminal update). The text now describes the lag of the terminal values and its propagation by bootstrapping (labelled as the explanation consistent with the numbers).
- Terminal-state reward convention now stated explicitly (reward received on leaving the terminal state; V(goal)=+1, V(trap)=-1); the zero MC variance at states 16 and 21 is explained by this.
- Variance claim made precise: MC variance is larger only in states 11-15 and 18-20 (8 of 22); TD(0) is larger in the other 14 states, all below 9e-4. Average variance MC 8.0e-4 vs TD(0) 3.8e-4. The statement "MC bias is mostly sampling noise" was dropped: the z-scores in the table show a tiny but statistically visible negative MC bias (about -0.001) in states 0 and 5, and +0.014 in state 13; all |bias| <= 0.015.
- The bias explanation for TD(0) is marked as a finite-training effect (alpha=0.01, 300 episodes) that was not tested with other settings.
- Floats (table, figures) moved outside the answer environment.

Checks of the code against the sample solutions (not part of the report): with `main.py` settings our outputs equal the pictures in `sample_solutions/` for MC prediction, TD(0), N-step TD, MC control and Q-Learning; SARSA differs by at most about 0.02 in state values.

## 8. W&B native charts (run `report_figures`)

- Run: https://wandb.ai/r13945041-national-taiwan-university/rl-hw2/runs/mhvbrekr (name `report_figures`, id `mhvbrekr`, project `rl-hw2`; project page https://wandb.ai/r13945041-national-taiwan-university/rl-hw2).
- Server check (via `wandb.Api()`): run exists, state `finished`; 9 table files and 9 png files are stored on the server; summary `n_charts=9`, `n_media=9`. The downloaded table files were counted row by row (below), so nothing was truncated.
- Script: `report_draft/wandb_report_figures.py` (inputs: `report_figs/*.npz` and `report_draft/images/*.png` only; nothing was retrained; credentials come from the existing `wandb login`, none are read or printed by the script).
- Charts are native `wandb.plot.line_series` custom charts, logged under the key shown; in the run page they appear in the workspace panels with the titles below. **Per-chart URLs**: W&B does not expose a permalink for each custom-chart panel through the API, so only the run URL is given; open the run and use the panel title / key to find a chart.

| Key | Title (series) | x | rows in table (points per series x series) |
|---|---|---|---|
| `charts/Q1_prediction_mean_vs_GT` | mean estimate over 50 seeds vs GT (GT, MC (GT+bias), TD(0) (GT+bias)) | state 0..21 | 66 (22 x 3) |
| `charts/Q1_prediction_bias` | bias per state (MC, TD(0)) | state | 44 (22 x 2) |
| `charts/Q1_prediction_variance` | variance per state, 1/n (MC, TD(0)) | state | 44 (22 x 2) |
| `charts/Q2_MC_return` | MC rolling-10 return (eps 0.1/0.2/0.3/0.4) | episode | 47200 (11800 x 4) |
| `charts/Q2_SARSA_return` | SARSA rolling-10 return | episode | 47200 (11800 x 4) |
| `charts/Q2_Q-Learning_return` | Q-Learning rolling-10 return | episode | 27200 (6800 x 4) |
| `charts/Q3_MC_loss` | MC rolling-10 absolute loss | episode | 47200 (11800 x 4) |
| `charts/Q3_SARSA_loss` | SARSA rolling-10 absolute loss | episode | 47200 (11800 x 4) |
| `charts/Q3_Q-Learning_loss` | Q-Learning rolling-10 absolute loss | episode | 27200 (6800 x 4) |

Media (`wandb.Image`, keys `media/<name>`): the 9 report images `MC_loss`, `SARSA_loss`, `Q-Learning_loss`, `MC_return_zoom`, `SARSA_return_zoom`, `Q-Learning_return_zoom`, `prediction_bias`, `prediction_variance`, `prediction_vs_gt`.

### Sampling rule (documented as requested)
The saved arrays already contain the rolling-10 values, which are logged unchanged (no extra smoothing). For the control charts every episode with index 0..1999 is kept and afterwards every 10th episode (2000, 2010, ...), x = 0-based episode index, so the last plotted x is 99990 (MC, SARSA) or 49990 (Q-Learning); this gives 11800 / 6800 points per series (episodes_total: MC 100000, SARSA return 100000, SARSA loss 99999, Q-Learning 50000; recorded in the run summary under `sampling`). The prediction charts use all 22 states. The default `wandb.Table.MAX_ROWS` is 10000 and would have silently truncated the tables (the last series would have been cut off), so the script raises it to 60000 (still below `MAX_ARTIFACT_ROWS` = 200000); W&B warns that very large tables can be slower to query in the UI.

### Differences between the W&B charts and the matplotlib figures in the report
1. W&B control charts are sampled (all of the first 2000 episodes, then every 10th); the matplotlib `*_return.png` / `*_loss.png` plot every episode.
2. The W&B loss charts are not given a log y-axis by the script (the matplotlib loss figures use one); set the axis scale in the panel settings if the same look is wanted. Likewise the MC return chart is not clipped, so its y-range is dominated by the first catastrophic episodes (minimum -142219.6); zoom / set the y-range in the UI, or use the first-2000-episodes view.
3. The `*_return_zoom.png` figures (first 1500 episodes, clipped, and 1000-episode block means) exist in W&B only as images (`media/...`), not as native charts; the block-mean panel is not a separate native chart.
4. The mean-vs-GT chart uses MC = GT + bias and TD(0) = GT + bias reconstructed from the saved bias arrays (the per-seed values were not saved), and it has no error bars; the matplotlib `prediction_vs_gt.png` additionally shows mean +- std.
5. The older runs `prediction_bias_variance`, `control_MC`, `control_SARSA`, `control_Q-Learning`, `prediction_vs_gt` (ids cyib5sxx, fchyn2sp, qqd0kqai, prlty0pk, uf2451cz) are unchanged; their control charts are auto-generated history charts logged every 100 episodes. `report_figures` is the run meant for the report.

## 9. Source archive
`report_draft/source_evidence.zip` (no credentials; a grep for key/token/password/netrc in the included code found nothing) contains: `report_figs/prediction_stats.npz`, `report_figs/MC_curves.npz`, `report_figs/SARSA_curves.npz`, `report_figs/Q-Learning_curves.npz`, `algorithms.py`, `experiments.py`, `gridworld.py`, `maze.txt`, `2026_Assignment_2.pdf` (the 2026 slides read for this report; the older `assignment_2.pdf` inside the original course zip is not included). `experiments.py` also reads `sample_solutions/prediction_GT.npy` (not included; the GT values are stored inside `prediction_stats.npz` as `gt`).
