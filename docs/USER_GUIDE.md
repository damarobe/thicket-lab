# User guide

This guide covers every view of THICKET Lab, what each control does, and experiments worth trying. For installation see the [README](../README.md#installation); for the theory behind each view see [METHOD.md](METHOD.md).

- [Layout and navigation](#layout-and-navigation)
- [Overview](#overview)
- [Forest Belief](#forest-belief)
- [Active Perception](#active-perception)
- [Localization](#localization)
- [Closed-Loop Flight](#closed-loop-flight)
- [Model Training](#model-training)
- [Replication](#replication)
- [Runtime](#runtime)
- [Troubleshooting](#troubleshooting)

## Layout and navigation

The sidebar lists the views. The small tag next to a view gives the paper stage it covers. At the bottom of the sidebar, three status lights show whether the backend is reachable, whether the completion model is loaded, and whether replication results exist on disk.

**Paper overlay** (top right) adds the manuscript's values to every table and chart: in brackets in tables, as hollow white diamonds in charts.

All 3D views use the same controls:

| Action | Mouse |
|---|---|
| Orbit | left-drag |
| Pan | right-drag, or shift + left-drag |
| Zoom | scroll |
| Reset camera | double-click |

Long jobs (flight episodes, training, replication) run in the background on the server. A progress bar shows the current stage, and you can switch views while a job runs.

## Overview

<img src="images/overview.png" width="100%" alt="Overview">

The overview has a rotating 3D preview of the default scene, the six pipeline stages (click one to open its view), eight headline numbers comparing the simulator with the paper, and two summary charts. The headline numbers and charts come from the last saved replication.

## Forest Belief

Stages 1–3: generate a forest, sweep the stereo camera, and sample the branch-graph posterior.

<img src="images/belief.png" width="100%" alt="Forest Belief">

### Controls

| Control | Effect |
|---|---|
| Seed | Random seed of the forest |
| Trunk density | Upper bound on trunks per m² |
| Occlusion (foliage) | Number and size of foliage clumps; higher values hide more structure |
| Branch thickness | Scales every branch radius; below 1.0 more branches fall under the detection limit |
| Understory stems | Thin vertical stems in the flight band |
| Species | `mixed`, `conifer` (more horizontal, straighter) or `broadleaf` (more upright, curvier) |
| Viewpoint x / y, Yaw | Final camera position and heading |
| Views in sweep | Number of frames taken while moving forward to the viewpoint |
| Depth-hole rate | Fraction of stereo rays that return nothing |
| Perception method | One of the five methods compared in Table I |
| Posterior samples M | Number of graph samples (THICKET only) |

### The 3D view

| Colour | Meaning |
|---|---|
| Green points | Branch points that were detected |
| Amber points | Branch points in view but too thin to detect |
| Red points | Branch points hidden behind foliage or a trunk |
| Grey points | Branch points outside the field of view |
| Multicoloured strands | Posterior samples, one colour per sample |
| Yellow / blue dots | Dangling fragment ends (outer / trunk side) with proposed continuations |
| Pink dots | Ends where the decoder gave no confident completion |
| White segments | Bridges between aligned fragment ends |
| Grey translucent squares | Unknown voxels ($m^{\text{seen}}=0$) |

The **Layers** box in the top-right corner turns each group on or off. Occupied voxels are off by default.

### Inspector

- **Perception & topology** gives this scene's E1–E2 metrics, with the paper value for the selected method underneath. *Critical FN* counts ground-truth branches inside the straight flight corridor that the belief treats as free.
- **Floored occupancy** is a horizontal slice at camera height. Switch between $\tilde p$ (floored), $\hat p_{\text{occ}}$ (samples only) and the unknown mask.
- **Endpoint uncertainty** plots aleatoric against epistemic variance for each dangling end, on log scales.

### Experiments

1. **What occlusion does to the belief.** Generate with occlusion 0.5, then 2.4, keeping the seed. Compare the red share in 3D, the unknown area in the slice, and the number of hypothesis groups.
2. **Deterministic vs stochastic.** Keep the scene and switch the method between *Graph completion, no uncertainty* and *THICKET*. The deterministic version proposes one continuation per end and does not floor unknown space, so its critical FN is usually higher.
3. **More samples.** Raise M from 4 to 48. Coverage rises slowly and inference time grows roughly linearly.
4. **The resolution limit.** Set branch thickness to 0.5 and move the viewpoint back and forth. Thin branches turn green only when the camera gets close.

## Active Perception

Stage 5. This view uses the scene last generated in Forest Belief.

<img src="images/active.png" width="100%" alt="Active Perception before executing">

### Controls

| Control | Effect |
|---|---|
| Lateral offset | Bends the candidate corridor 𝒞 left or right |
| Length | Corridor length |
| Score sensing maneuvers | Evaluates the seven maneuvers |
| Execute best & re-observe | Flies the best maneuver, takes a new frame and rebuilds the posterior |

### Reading the results

- **Maneuver scores** stacks the four terms of $Q_{\text{view}}$ for each maneuver; the white diamond is the total.
- **Ranking** sorts maneuvers by $Q_{\text{view}}$ and marks those that fail the chance constraint.
- **Collision-critical groups** shows, for each hypothesis group near the corridor, the probability $q_g$ that it crosses the corridor and its entropy $H_b(q_g)$. Groups with $q_g$ near 0.5 carry the most information.
- After execution, the left panel reports the corridor entropy before and after, and the change in thin recall, coverage and critical FN.

<img src="images/active_entropy.png" width="320" alt="Entropy reduction after executing a side-step">

### Experiments

1. Score, execute, then score again. The second round usually has fewer critical groups.
2. Point the corridor at an empty gap (large lateral offset). If no hypothesis can reach it, every maneuver scores near zero: there is nothing worth looking at.
3. Regenerate the scene with higher occlusion and compare how the ranking changes.

## Localization

Stage 4 and experiment E3.

<img src="images/localization.png" width="100%" alt="Localization">

### Controls

| Control | Effect |
|---|---|
| Seed | Forest and noise seed |
| Odometry | VINS-class or the noisier reactive VIO |
| Perturbation rate | Probability per step of an odometry spike (4× noise) |
| Landmark blackout | Number of steps without trunk observations, starting at step 46 |
| Trunk density | Number of available landmarks |

### Charts

- **Top-down trajectories**: ground truth (dotted white), the four estimators, and the trunks. The red band marks the blackout.
- **Position error over time** for each estimator.
- **Pose σ and r_inflate** for VIO alone and for THICKET; this is the margin added to the collision radius.
- **NEES and associations**: normalised estimation error squared (values above 9.21 mean the covariance is too optimistic), accepted trunk matches and rejected ambiguous matches per step.

The table at the bottom summarises ATE, relative error, yaw error, jumps, NEES violations, blackout drift and rejected matches.

### Experiments

1. Set trunk density to 0.04. With few landmarks, trunk anchoring helps less.
2. Raise the perturbation rate to 0.25 and compare the naive and robust trunk estimators.
3. Set the blackout to 30 steps and watch σ and r_inflate grow while no trunk is visible.

## Closed-Loop Flight

Stages 1–6 in the loop of Algorithm 1.

<img src="images/flight.png" width="100%" alt="Closed-Loop Flight">

### Controls

| Control | Effect |
|---|---|
| Method | seVAE-ORACLE reproduction, 2026-style baseline, LiDAR + occupancy MPC, THICKET without active sensing, THICKET full |
| Ablation | Removes one THICKET module (only with *THICKET full*) |
| Stress | Robustness condition from experiment E6 |
| Seed | Forest seed; the same seed gives the same forest for every method |
| Field proxy | Combined shift: wind, depth holes, low light, conifer stand, registration offset |
| Fly episode | Runs the episode on the server (5–30 s) and loads the replay |

### Replay

The timeline at the bottom of the 3D view plays, pauses and scrubs through the episode. **Follow** keeps the camera on the vehicle.

| Element | Meaning |
|---|---|
| Green line | True path |
| Blue line | Onboard estimated path |
| Bright green curve | Trajectory chosen at this step |
| Blue / red curves | Ten cheapest candidates: passed / failed the chance constraint |
| Blue dots | Positions where a sensing maneuver was flown |
| Amber dots | Positions where the vehicle braked or hovered |
| Red marker | Collision point |

The HUD shows the step, the mode (**goal**, **sense**, **hover**, **brake**, **retreat**), the best candidate's risk against ε, how many of the 42 candidates passed, the collision radius and pose σ.

The side panel shows the outcome, a risk timeline coloured by mode (log scale, red dotted line at ε), clearance against the collision radius, the mode sequence, and the mean time per pipeline stage. Clicking a point in the timelines jumps the replay to that step. After a collision, a message reports the diameter of the branch that was hit and whether it had ever been detected.

### Experiments

1. Fly the same seed with every method. The baselines that ignore unknown space tend to hit branches they never detected.
2. With THICKET full, try the ablations *− unknown-space mask* and *− safety supervisor* on the same seed.
3. Apply the *Wind-induced branch motion* stress. Branches move after they are observed, which breaks the static-geometry assumption.

## Model Training

The PyTorch completion decoder.

<img src="images/training.png" width="100%" alt="Model Training">

| Control | Effect |
|---|---|
| Training scenes | Number of generated forests used to make training samples (about 1,200 samples per scene) |
| Epochs | Epochs per ensemble member |
| Seed | Seed for data generation and initialisation |

Training replaces the model in the running server and saves it to `models/completion_mdn.pt`. The charts show:

- training and validation negative log-likelihood for each of the three members;
- PIT histograms for the three predicted quantities, which should be close to flat if the predicted spread is right;
- empirical coverage of the 90 % predictive interval, which should be close to 0.9;
- predicted against true hidden length on validation samples.

The card on the right lists the architecture and validation errors.

## Replication

Experiments E1–E6 on the simulator. The bundled results load automatically.

| Button | Perception scenes | Occlusion scenes per level | Episodes per configuration | Time on 2 cores |
|---|---|---|---|---|
| Quick run | 8 | 5 | 8 | ≈ 5 min |
| Standard | 14 | 8 | 16 | ≈ 12 min |
| Full replication | 24 | 12 | 30 | ≈ 25–30 min |

A run overwrites `results/replication.json`. Episodes run in parallel on up to four worker processes.

| Tab | Content |
|---|---|
| E1–E2 Perception | Table I with 95 % intervals, Fig. 3 |
| E4–E5 Navigation | Table II, success with intervals, collisions per km, completion–risk trade-off, outcome composition |
| Ablation | Table III and the Fig. 4 waterfall |
| Sensitivity | Fig. 5: recall by branch diameter, critical FN by occlusion level, relative reduction against RGB |
| E6 Robustness | Fig. 6 heatmaps for the simulator and the paper, stop rate against collision rate |
| Calibration | Reliability diagram, cost-weighted selective risk against coverage, value of information per ablation |
| E3 Localization | Summary across stands and an example run |
| Collision forensics | Diameter of every branch a method hit, split by whether it had ever been detected |

<img src="images/rep_ablation.png" width="100%" alt="Ablation tab">

## Runtime

Experiment E7.

<img src="images/runtime.png" width="100%" alt="Runtime">

Per-stage p50, p95 and p99 latency for THICKET, the end-to-end latency histogram, and p95 latency per method next to the paper's reported values. These timings are for this Python implementation on your CPU. The paper reports an embedded GPU target, so only the comparison between methods is meaningful.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Blank 3D view | The browser has WebGL disabled. Enable hardware acceleration, or try another browser. |
| Charts missing | Check that `frontend/vendor/plotly.min.js` exists; it is loaded locally. |
| "Scene expired – regenerate" in Active Perception | The server keeps the last 12 scenes in memory. Press **Generate & infer** again. |
| Red status light for the model | `models/completion_mdn.pt` is missing. The server trains a new model at the first request (about 15 s), or use **Model Training**. |
| Replication is slow | Runs use up to four worker processes. Close other CPU-heavy programs, or use **Quick run**. |
| Port 8000 in use | `python run.py --port 8080` |
