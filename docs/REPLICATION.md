# Replication

This document describes how the lab replicates the THICKET experiments, lists every result of the bundled run next to the manuscript's value, and explains how to run new replications.

**The replication runs on a simulated forest.** The manuscript evaluates on NIBIO below-canopy data, WildScenes and physical flights. None of those are used here. The lab follows the same experimental design on procedurally generated stands where the true branch geometry is known. Its numbers are simulator evidence and are not expected to match the paper one to one. See [METHOD.md](METHOD.md#how-this-implementation-differs-from-the-paper) for the components this implementation simplifies.

- [Protocol](#protocol)
- [Summary](#summary)
- [Results](#results)
- [Figures](#figures)
- [Running a replication](#running-a-replication)

## Protocol

| Experiment | What is varied | Setup |
|---|---|---|
| E1–E2 perception and topology | 5 perception methods | 4-view stereo sweep at 2 m altitude; evaluation region 1.8–6.5 m ahead, ±3 m lateral, 0.8–3.6 m high; one random forest per scene |
| Sensitivity | diameter bins; foliage scale 0.5 / 1.0 / 1.6 / 2.4 | RGB, deterministic and THICKET only |
| E3 localization | 4 estimators | 24 m weaving path, odometry spikes at 6 % of steps, 12-step landmark blackout |
| E4–E5 navigation | 5 methods + field proxy | 24 m × 10 m stands, start to goal along the long axis, 0.5 s replanning, at most 100 steps |
| Ablation | THICKET with one module removed | same stands and seeds as E4 |
| E6 robustness | 7 stress conditions | THICKET full |
| E7 runtime | — | timings recorded during the E4 THICKET runs |

Every method in E4 flies the same 30 stands (seeds 7000–7029), so the comparison is paired.

**Metrics.**

- *Point-estimate metrics* (mIoU, skeleton F₁, Chamfer distance) score the posterior consensus, the points with $\hat p_{\text{occ}}\ge 0.5$. Tolerance is 6 cm, or 3.5 cm for skeleton F₁.
- *Coverage metrics* (thin recall, recall by diameter, edge F₁, coverage) count a ground-truth point as recovered when $\hat p_{\text{occ}}\ge 0.125$, that is, when at least 2 of 16 samples place a branch there.
- *Critical FN* is the fraction of ground-truth branches inside the prospective corridor whose corridor points the belief treats as free. Methods with an unknown-space mask count unknown voxels as not free.
- *Success* means the onboard estimate reached the goal with the true vehicle within 1.5 m, with no collision and without stalling for 14 steps.
- *ECE* is computed on candidate trajectories: the soft belief probability of collision against whether that candidate collides with the true geometry over its horizon.
- *VOI* is the realised decision value of each sensing maneuver against the ground truth (Eq. 19).
- Intervals are 95 % normal intervals across scenes or episodes.

## Summary

Where the simulator agrees with the paper:

- Mission success ranks the methods as in the paper: seVAE-ORACLE 43 % < 2026-style baseline 60 % < LiDAR + occupancy 70 % < THICKET 87–90 %.
- THICKET reduces collisions per km by about 79 % against the 2026-style baseline (paper: 67 %).
- Stochastic completion lowers critical false negatives from 0.324 to 0.099 (paper: 0.143 to 0.096), and keeps them low at every occlusion level.
- Removing the unknown-space mask has the largest effect on critical false negatives during flight (0.071 → 0.280).
- Realised value of information is positive: 0.148 per sensing decision (paper: 0.184).
- Trunk anchoring lowers absolute trajectory error against VIO alone (0.49 → 0.43 m).

Where it does not:

- Active sensing does not raise success. THICKET full reaches 86.7 % and THICKET without active sensing 90.0 %; the intervals are about ±12 points, so the two cannot be told apart at n = 30.
- Removing the unknown-space mask does not lower success, and most single-module removals change success by less than the interval width. The largest success drop comes from removing the connectivity prior (−13 points).
- The stochastic posterior improves coverage metrics but scores lower than deterministic completion on mIoU, skeleton F₁ and Chamfer distance.
- Thin-branch recall is far below the reported value (0.34 vs 0.84). A simulated 640 px, 90° stereo pair cannot resolve 4–10 mm branches beyond a few metres.
- Collision rates per km are 3–15× higher than reported for every method.
- The calibration gap between deterministic and stochastic beliefs is not reproduced (ECE 0.056 vs 0.053).
- Robust association rejects almost no matches in these stands, so it performs like naive association.
- Under stress, low light and depth dropout produce the most collisions; in the paper, wind does.

The [collision forensics](#figures) tab shows that most remaining collisions, for every method, are with 4–10 mm branches the sensor never detected.

## Results

Bundled run: mode *full*, 24 perception scenes, 12 scenes per occlusion level, 30 episodes per navigation configuration, 8 localization stands; 23.9 minutes on 2 CPU cores. Small numbers in parentheses or marked *paper* are the manuscript's values.

### Table I — perception and topology (E1–E2)

| Method | mIoU | Thin recall | Skeleton F₁ | 3D CD (cm) | Edge F₁ | Critical FN | Coverage | Precision |
|---|---|---|---|---|---|---|---|---|
| RGB segmentation baseline | 0.641 ± 0.018<br><sub>paper 0.764</sub> | 0.058 ± 0.022<br><sub>paper 0.583</sub> | 0.389 ± 0.044<br><sub>paper 0.642</sub> | —<br><sub>paper —</sub> | —<br><sub>paper —</sub> | 0.479<br><sub>paper 0.287</sub> | 0.316 ± 0.035 | 0.970 ± 0.008 |
| Semantic depth encoder | 0.688 ± 0.017<br><sub>paper 0.798</sub> | 0.108 ± 0.028<br><sub>paper 0.691</sub> | 0.505 ± 0.035<br><sub>paper 0.703</sub> | 3.92 ± 0.48<br><sub>paper 5.84</sub> | —<br><sub>paper —</sub> | 0.380<br><sub>paper 0.219</sub> | 0.404 ± 0.033 | 0.994 ± 0.002 |
| Topology-aware branch reproduction | 0.709 ± 0.019<br><sub>paper 0.856</sub> | 0.168 ± 0.035<br><sub>paper 0.748</sub> | 0.546 ± 0.035<br><sub>paper 0.801</sub> | —<br><sub>paper —</sub> | 0.555 ± 0.057<br><sub>paper 0.737</sub> | 0.338<br><sub>paper 0.174</sub> | 0.448 ± 0.036 | 0.995 ± 0.002 |
| Graph completion, no uncertainty | 0.743 ± 0.019<br><sub>paper 0.849</sub> | 0.322 ± 0.051<br><sub>paper 0.782</sub> | 0.594 ± 0.033<br><sub>paper 0.824</sub> | 3.33 ± 0.27<br><sub>paper 3.76</sub> | 0.650 ± 0.045<br><sub>paper 0.798</sub> | 0.324<br><sub>paper 0.143</sub> | 0.560 ± 0.038 | 0.853 ± 0.023 |
| THICKET: stochastic graph posterior | 0.725 ± 0.019<br><sub>paper 0.867</sub> | 0.337 ± 0.050<br><sub>paper 0.843</sub> | 0.535 ± 0.033<br><sub>paper 0.861</sub> | 3.78 ± 0.43<br><sub>paper 3.21</sub> | 0.661 ± 0.046<br><sub>paper 0.846</sub> | 0.099<br><sub>paper 0.096</sub> | 0.571 ± 0.039 | 0.797 ± 0.041 |

### Recall by branch diameter (Fig. 5a)

| Method | 4–10 mm | 10–20 mm | > 20 mm |
|---|---|---|---|
| RGB segmentation baseline | 0.058 <sub>(0.520)</sub> | 0.252 <sub>(0.646)</sub> | 0.551 <sub>(0.865)</sub> |
| Graph completion, no uncertainty | 0.322 <sub>(0.720)</sub> | 0.597 <sub>(0.844)</sub> | 0.691 <sub>(0.936)</sub> |
| THICKET: stochastic graph posterior | 0.337 <sub>(0.790)</sub> | 0.612 <sub>(0.896)</sub> | 0.697 <sub>(0.951)</sub> |

### Critical FN by occlusion level (Fig. 5b)

| Method | Low | Moderate | High | Extreme |
|---|---|---|---|---|
| RGB segmentation | 0.296 <sub>(0.105)</sub> | 0.382 <sub>(0.195)</sub> | 0.604 <sub>(0.335)</sub> | 0.516 <sub>(0.513)</sub> |
| Deterministic graph | 0.148 <sub>(0.052)</sub> | 0.206 <sub>(0.090)</sub> | 0.375 <sub>(0.161)</sub> | 0.290 <sub>(0.269)</sub> |
| THICKET | 0.037 <sub>(0.034)</sub> | 0.000 <sub>(0.057)</sub> | 0.042 <sub>(0.108)</sub> | 0.000 <sub>(0.185)</sub> |

### Table II — navigation (E4–E5)

| Method | Success | Collisions/km | Time (s) | View move (m) | p95 (ms) | Stop rate | Critical FN | n |
|---|---|---|---|---|---|---|---|---|
| Reproduced seVAE-ORACLE | 43.3 % ± 17.7 <sub>(74.0 %)</sub> | 36.42 <sub>(2.50)</sub> | 17.9 ± 0.3 <sub>(91.4)</sub> | — | 22 <sub>(42.6)</sub> | 1.1 % | 0.787 | 30 |
| Enhanced 2026-style baseline | 60.0 % ± 17.5 <sub>(85.0 %)</sub> | 13.79 <sub>(1.35)</sub> | 22.8 ± 4.3 <sub>(82.7)</sub> | — | 21 <sub>(58.3)</sub> | 21.9 % | 0.454 | 30 |
| LiDAR + occupancy MPC | 70.0 % ± 16.4 <sub>(82.0 %)</sub> | 15.24 <sub>(1.58)</sub> | 21.6 ± 3.5 <sub>(79.3)</sub> | — | 79 <sub>(51.7)</sub> | 15.3 % | 0.385 | 30 |
| THICKET w/o active sensing | 90.0 % ± 10.7 <sub>(87.0 %)</sub> | 1.42 <sub>(1.11)</sub> | 23.6 ± 4.4 <sub>(84.6)</sub> | — | 162 <sub>(76.4)</sub> | 21.9 % | 0.087 | 30 |
| THICKET full | 86.7 % ± 12.2 <sub>(93.0 %)</sub> | 2.85 <sub>(0.45)</sub> | 23.7 ± 4.3 <sub>(89.2)</sub> | 0.7 <sub>(4.8)</sub> | 174 <sub>(94.8)</sub> | 17.6 % | 0.071 | 30 |
| THICKET full / field proxy (shifted sim.) | 86.7 % ± 12.2 <sub>(83.3 %)</sub> | 5.82 <sub>(1.05)</sub> | 23.3 ± 4.8 <sub>(103.8)</sub> | 0.7 <sub>(6.3)</sub> | 154 <sub>(118.6)</sub> | 13.0 % | 0.253 | 30 |

### Table III — module ablation

| Configuration | Success | Critical FN | VOI | Collisions/km | Sensing maneuvers |
|---|---|---|---|---|---|
| Full THICKET | 0.867 <sub>(0.930)</sub> | 0.071 <sub>(0.096)</sub> | 0.148 <sub>(0.184)</sub> | 2.85 | 109 |
| - graph connectivity prior | 0.733 <sub>(0.857)</sub> | 0.082 <sub>(0.153)</sub> | 0.253 <sub>(0.117)</sub> | 4.55 | 91 |
| - mixture / belief diversity | 0.900 <sub>(0.873)</sub> | 0.087 <sub>(0.141)</sub> | 0.297 <sub>(0.092)</sub> | 2.84 | 18 |
| - active-view policy | 0.900 <sub>(0.870)</sub> | 0.087 <sub>(0.143)</sub> | 0.000 <sub>(0.000)</sub> | 1.42 | 0 |
| - landmark localization | 0.833 <sub>(0.890)</sub> | 0.045 <sub>(0.119)</sub> | 0.118 <sub>(0.156)</sub> | 1.43 | 210 |
| - unknown-space mask | 0.867 <sub>(0.833)</sub> | 0.280 <sub>(0.178)</sub> | 0.196 <sub>(0.138)</sub> | 4.28 | 80 |
| - safety supervisor | 0.900 <sub>(0.863)</sub> | 0.077 <sub>(0.096)</sub> | 0.194 <sub>(0.181)</sub> | 2.83 | 77 |

### Robustness (E6, Fig. 6)

| Condition | Collisions/km | ECE | Stop rate (%) | Success |
|---|---|---|---|---|
| Nominal held-out forest | 2.85 <sub>(0.45)</sub> | 0.053 <sub>(0.028)</sub> | 17.6 <sub>(4.0)</sub> | 86.7 % |
| Smallest branch diameter | 6.25 <sub>(1.15)</sub> | 0.063 <sub>(0.061)</sub> | 14.6 <sub>(12.3)</sub> | 76.7 % |
| 50% depth dropout | 7.31 <sub>(0.85)</sub> | 0.055 <sub>(0.047)</sub> | 15.0 <sub>(21.7)</sub> | 83.3 % |
| Low-light and motion blur | 8.65 <sub>(1.20)</sub> | 0.064 <sub>(0.069)</sub> | 16.8 <sub>(18.7)</sub> | 80.0 % |
| Wind-induced branch motion | 4.22 <sub>(1.55)</sub> | 0.056 <sub>(0.083)</sub> | 13.3 <sub>(16.7)</sub> | 83.3 % |
| Stereo-IMU offset | 5.95 <sub>(1.35)</sub> | 0.054 <sub>(0.074)</sub> | 18.4 <sub>(19.3)</sub> | 76.7 % |
| Cross-site / species shift | 4.14 <sub>(0.95)</sub> | 0.067 <sub>(0.057)</sub> | 13.5 <sub>(13.7)</sub> | 90.0 % |

### Calibration

| Variant | ECE | Brier | Candidates | Base collision rate |
|---|---|---|---|---|
| Deterministic graph (− belief diversity) | 0.056 | 0.048 | 6440 | 0.292 |
| THICKET full | 0.053 | 0.055 | 7270 | 0.340 |

Paper: ECE 0.051 (deterministic) and 0.028 (THICKET).

### Localization (E3)

| Estimator | ATE RMSE (m) | RPE-5 (m) | Yaw RMSE (°) | NEES violations | Blackout drift (m) | Rejected matches |
|---|---|---|---|---|---|---|
| VIO only | 0.492 ± 0.239 | 0.040 ± 0.004 | 3.58 ± 1.52 | 0.226 ± 0.145 | 0.123 ± 0.070 | 0.0 |
| Trunk-anchored, naive association | 0.415 ± 0.197 | 0.054 ± 0.006 | 3.62 ± 1.61 | 0.395 ± 0.190 | 0.051 ± 0.074 | 0.0 |
| THICKET robust + rejection | 0.429 ± 0.208 | 0.054 ± 0.006 | 3.75 ± 1.72 | 0.400 ± 0.186 | 0.054 ± 0.074 | 0.1 |
| LiDAR-inertial reference | 0.131 ± 0.058 | 0.014 ± 0.001 | 0.90 ± 0.35 | 0.049 ± 0.070 | 0.027 ± 0.019 | 0.0 |

### Runtime (E7), THICKET full, ms per step

| Stage | p50 | p95 | p99 |
|---|---|---|---|
| localize | 11.1 | 19.5 | 22.9 |
| perceive | 14.9 | 20.6 | 24.4 |
| posterior | 99.5 | 125.3 | 168.8 |
| active | 0.0 | 20.4 | 27.1 |
| plan | 8.4 | 11.7 | 15.1 |
| supervise | 0.2 | 0.4 | 0.6 |
| total | 137.1 | 174.1 | 207.8 |

## Figures

| | |
|---|---|
| <img src="images/rep_perception.png" alt="Perception tab"><br>E1–E2 perception, Table I and Fig. 3 | <img src="images/rep_navigation.png" alt="Navigation tab"><br>E4–E5 navigation, Table II |
| <img src="images/rep_ablation.png" alt="Ablation tab"><br>Ablation, Table III and Fig. 4 | <img src="images/rep_sensitivity.png" alt="Sensitivity tab"><br>Sensitivity, Fig. 5 |
| <img src="images/rep_robustness.png" alt="Robustness tab"><br>E6 robustness, Fig. 6 | <img src="images/rep_calibration.png" alt="Calibration tab"><br>Calibration and value of information |
| <img src="images/rep_forensics.png" alt="Collision forensics tab"><br>Collision forensics | <img src="images/runtime.png" alt="Runtime view"><br>E7 runtime |

## Running a replication

From the app, open **Replication** and choose *Quick run*, *Standard* or *Full replication*. The result replaces `results/replication.json`.

From the command line:

```bash
python - <<'PY'
import sys; sys.path.insert(0, "backend")
from thicket import experiments as ex
res = ex.replicate("standard", workers=4)          # quick | standard | full
ex.save_results(res)                                # writes results/replication.json
PY
```

`replicate` also takes `sections`, a subset of `["perception", "occlusion", "localization", "navigation", "ablation", "robustness"]`, to re-run part of the study.

| Mode | Perception scenes | Occlusion scenes / level | Episodes / configuration | Localization stands | Time on 2 cores |
|---|---|---|---|---|---|
| quick | 8 | 5 | 8 | 3 | ≈ 5 min |
| standard | 14 | 8 | 16 | 5 | ≈ 12 min |
| full | 24 | 12 | 30 | 8 | ≈ 25–30 min |

Navigation, ablation and robustness episodes run on a process pool of up to four workers. All seeds are fixed, so a run on the same code reproduces the same numbers up to floating-point differences between machines.

To add a method, add an entry to `METHODS` in `backend/thicket/navigation.py` (navigation) or `P_METHODS` in `backend/thicket/experiments.py` (perception), and its paper values, if any, to `paper_reference.py`. The new method appears in the app's selectors after a restart.
