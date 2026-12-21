# The THICKET method, stage by stage

This document explains each part of THICKET, gives the equations from the manuscript, and points to the code in `backend/thicket/` that implements them. The last section lists where this implementation simplifies the paper.

<img src="images/pipeline.svg" width="100%" alt="THICKET pipeline">

- [Problem formulation](#problem-formulation)
- [Stage 1–2: forest, sensing and the three-state map](#stage-12-forest-sensing-and-the-three-state-map)
- [Stage 3: the branch-graph posterior](#stage-3-the-branch-graph-posterior)
- [Stage 4: trunk-anchored localization](#stage-4-trunk-anchored-localization)
- [Stage 5: counterfactual active perception](#stage-5-counterfactual-active-perception)
- [Stage 6: chance-constrained planning and the supervisor](#stage-6-chance-constrained-planning-and-the-supervisor)
- [Algorithm 1: the closed loop](#algorithm-1-the-closed-loop)
- [Parameters](#parameters)
- [How this implementation differs from the paper](#how-this-implementation-differs-from-the-paper)

---

## Problem formulation

The vehicle state is $x_t=(R_t,p_t,v_t,\omega_t,b^a_t,b^g_t)$ and the true local forest is a branch graph $\mathcal G^*_t$ with occupied set $\mathcal O(\mathcal G^*_t)$. For a candidate trajectory $\pi$ over horizon $T$ the swept volume is

$$\mathcal V(\pi)=\bigcup_{\tau\in[0,T]}\big(R_\pi(\tau)\mathcal A+p_\pi(\tau)\big),$$

and the event the planner cares about is

$$C(\pi,G,\xi)=\mathbf 1\{\mathcal V(\pi;\xi)\cap\mathcal O(G)\neq\varnothing\},$$

where $\xi$ samples pose, tracking and branch-motion uncertainty. The robot never knows $\mathcal G^*_t$. It keeps a belief

$$b_t=\big(q_\theta(\mathcal G_t\mid o_{1:t},u_{1:t-1}),\ q(x_t),\ m^{\text{seen}}_t\big)$$

and chooses trajectories that keep $\Pr(C=1\mid b_t)$ below a bound $\varepsilon$ while making progress. That probability is a model-based belief, not a frequency guarantee.

**In the code.** `navigation.true_collision` evaluates $C$ against the ground truth; `navigation.evaluate_risk` evaluates the belief version against posterior samples.

## Stage 1–2: forest, sensing and the three-state map

### The forest

`forest.generate_scene` places trunks by Poisson-disc sampling and grows branches as tapered tubes,

$$\mathcal O(G)=\bigcup_{e\in E}\bigcup_{s\in[0,1]}B\big(\gamma_e(s),r_e(s)\big),\qquad r_e(s)=r_{e,0}(1-\rho_e s)^{\kappa_e},$$

with primary and secondary branches, ground-anchored understory stems, oblique deadwood twigs and foliage clumps that occlude but are not obstacles. Species presets (`mixed`, `conifer`, `broadleaf`) change branch elevation, curvature and length. Wind moves each branch point by an amount that grows with its distance from the trunk (`Scene.points_at`).

### Detecting thin branches

A branch point is detectable only if it is in the field of view, not hidden behind a trunk or foliage (`segment_occluded`), and wide enough in the image. With focal length $f$ in pixels and depth $z$, the branch spans $w=f\cdot 2r/z$ pixels and is detected with probability

$$p_{\text{det}}=\sigma\!\left(\frac{w-w_0}{0.35}\right)(1-h),$$

where $w_0$ is the encoder's 50 % width and $h$ the depth-hole rate. Each perception method in the experiments is a different $w_0$: a weaker encoder needs a wider branch. Detected points get depth noise $\sigma=0.006+0.0016\,d^2$ m along the ray. The LiDAR model replaces the pixel width with beam spacing.

A 6 mm branch 4 m in front of a 640 px, 90° stereo camera covers about 0.5 px, so it is in view but undetectable. The Forest Belief view colours such points amber.

### The three-state map

`forest.carve` casts a grid of rays from the camera. Voxels before the first hit become **free**, the hit voxel becomes **occupied**, and everything else stays **unknown**. Rays that fall into a depth hole carve nothing. This is $m^{\text{seen}}_t$: occluded rays and holes are never read as background. A thin branch that the rays passed straight through leaves a free voxel behind it, which is the failure mode the paper is about.

## Stage 3: the branch-graph posterior

<img src="images/belief_concept.svg" width="100%" alt="Observed fragment, hypotheses and corridor">

### Fragments and dangling ends

Detected points are accumulated (`DetectionMemory`) and grouped into ordered fragments along each branch (`extract_fragments`). Each fragment has two ends. An end is a **completion candidate** if the space just ahead of it, along its tangent, is unknown. An end that runs into confirmed-free space is treated as a tip, and an end touching a known trunk as anchored.

### The completion decoder

Each dangling end is described by ten features: tangent direction, end radius, fragment length, bend, height, distance to the nearest trunk, alignment with that trunk, and whether it is the trunk-side end. A mixture density network maps the features to a $K=3$ component Gaussian mixture over the hidden continuation $y=(\log\ell,\theta_1,\theta_2)$: the chord length to where the branch reappears or ends, and its yaw and pitch deviation from the tangent.

Three networks are trained on bootstrap resamples (`CompletionEnsemble`). Sampling picks a member, then a component by its weight $\alpha_k$, then a Gaussian draw, which gives the mixture posterior

$$q_\theta(G\mid o_{1:t})=\sum_{k=1}^{K_G}\alpha_k(o_{1:t})\,q_{\theta,k}(G\mid o_{1:t}).$$

The law of total variance across members and components separates the **aleatoric** spread (within a member) from the **epistemic** spread (disagreement between members). When the total spread is too large the decoder returns *no confident completion* and the region stays unknown.

**Training** (`make_training_set`) follows the paper: take a known branch, keep a random window as the "visible" fragment, hide the rest, and ask the network to predict the hidden chord from the window's end. Trunk-side windows teach the network that base ends usually run back to a trunk. The loss is the mixture negative log-likelihood.

### Priors

`PosteriorBuilder.build` turns samples into branch curves and applies the structural priors:

- **Taper**: continuations shrink in radius away from the trunk and grow towards it.
- **Trunk attachment**: a base end pointing at a known trunk within 1.8 m attaches to the trunk surface in 80 % of samples.
- **Junction snapping**: a continuation that ends within 0.35 m of another fragment's end, in a compatible direction, snaps to it.
- **Bridges**: two aligned fragment ends less than 0.45 m apart are joined in a fraction of samples that grows with their alignment.
- **Evidence contradiction**: a continuation is cut at the first point that lies in confirmed-free space where a branch of that radius would have been detected from the current viewpoint. Thin continuations through free space survive, because the sensor could have missed them.

### Occupancy and the unknown floor

With $M$ samples $G^{(m)}$, the occupancy marginal is estimated by Monte Carlo (`Posterior.p_occ`),

$$\hat p_{\text{occ}}(x)=\frac1M\sum_{m=1}^M\mathbf 1\{x\in\mathcal O(G^{(m)})\},$$

and floored wherever the space was never measured,

$$\tilde p(x)=\max\{\hat p_{\text{occ}}(x),\ p_U\,(1-m^{\text{seen}}_t(x))\}.$$

$p_U$ is a conservative design constant, not an empirical collision probability. The Forest Belief view shows $\tilde p$, $\hat p_{\text{occ}}$ and the unknown mask as a slice at flight altitude.

## Stage 4: trunk-anchored localization

`localization.TrunkAnchoredEstimator` solves a sliding-window problem over the last $W$ poses,

$$\min_{T_{t-W:t},L}\ \sum_k\|r^{\text{IMU}}_k\|^2_{\Sigma_I^{-1}}+\sum_{(k,j)}\rho\big(\|r^{\text{trunk}}_{kj}\|^2_{\Sigma_T^{-1}}\big),$$

with odometry factors between consecutive poses, range-bearing factors to trunk landmarks, a Huber penalty $\rho$, shared odometry-bias states, and a prior that carries the marginalised oldest pose. It runs in SE(2) with altitude known.

Each trunk observation is gated by Mahalanobis distance. If a second landmark is almost as close as the best one (ratio below 1.5), the match is **rejected as ambiguous** rather than risk a wrong association. The marginal covariance of the latest pose $P_t$ inflates the collision radius:

$$r_{\text{inflate}}(\tau)=r_0+z_{1-\beta}\sqrt{n_\tau^\top P_p(\tau)\,n_\tau}+v_\tau\,\Delta t_{\text{react}}.$$

The implementation uses the largest eigenvalue of the position covariance in place of the hazard normal $n_\tau$. A small consistency floor is added to $P_t$ while trunks are not visible, so the covariance keeps growing during a blackout.

`localization.localization_run` (experiment E3) compares VIO alone, trunk anchoring with naive association, the robust version, and a LiDAR-inertial reference, and reports ATE, 5-step relative error, yaw error, NEES consistency, pose jumps and drift during a landmark blackout.

## Stage 5: counterfactual active perception

<img src="images/active_concept.svg" width="100%" alt="Active perception concept">

A sensing maneuver $a$ is short and dynamically feasible: yaw by ±35° or ±70°, side-step 0.65 m left or right, or climb 0.5 m. Only uncertainty about edges that can enter the corridor $\mathcal C$ counts:

$$\mathrm{IG}_{\mathcal C}(a)=H(G_{\mathcal C}\mid b_t)-\mathbb E_{o'\sim p_\psi(\cdot\mid b_t,a)}\big[H(G_{\mathcal C}\mid b_t,o',a)\big].$$

`navigation.corridor_ambiguity` finds the hypothesis groups that come within the collision radius plus 0.3 m of the corridor and, for each group $g$, the fraction $q_g$ of samples that do so. Its entropy is $H_b(q_g)$. A group that hits the corridor in every sample carries no information, because the decision is already clear.

`navigation.predicted_visibility` plays the role of $p_\psi$: for each hypothesis point it predicts whether the new viewpoint would see it (field of view, known trunks and observed occupied voxels as occluders, pixel-width detectability). The surrogate gain is

$$\widehat{\mathrm{IG}}_{\mathcal C}(a)=\sum_g H_b(q_g)\cdot\overline{p_{\text{see}}}(g\mid a)+0.25\min\!\big(1,\tfrac{\#\text{unknown corridor voxels seen}}{6}\big),$$

and each maneuver is scored as

$$Q_{\text{view}}(a)=\widehat{\mathrm{IG}}_{\mathcal C}(a)-\eta_d\,d(a)-\eta_e\,E(a)-\eta_r\,\widehat{\mathrm{Risk}}(a).$$

Maneuvers must pass the same chance constraint as goal trajectories. In flight, active perception is considered when no goal trajectory is safe, or when the best safe one has risk above $\varepsilon/2$; it runs if the best $Q_{\text{view}}$ exceeds 0.08.

### Realised value of information

After a maneuver, the episode records

$$\widehat{\mathrm{VOI}}=J(\pi^{\text{before}})-J(\pi^{\text{after}})-c(a),$$

with both costs evaluated against the ground truth (distance to goal after the plan, plus a collision penalty). VOI can be negative when the drone looked at something that did not matter.

## Stage 6: chance-constrained planning and the supervisor

### Candidates

`navigation.candidates` builds 42 quadratic Bézier trajectories from the current pose and heading: 7 lateral offsets × 3 altitude offsets × 2 speeds, over a 3 m lookahead.

### Belief risk and screening

For each candidate and each posterior sample, the minimum distance to observed points, sampled hypotheses and known trunks is compared with $R=r_A+r_{\text{inflate}}$. Counting colliding samples gives $\hat p$; unknown voxels along the first three quarters of the path add the floor $1-(1-p_U)^{n_u}$. The screening value $U_k$ replaces $\hat p$ with a Jeffreys upper bound at confidence $1-\delta$, which is how the finite number of samples enters:

$$U_k=1-\big(1-\mathrm{Beta}^{-1}_{1-\delta}(c_k+\tfrac12,\,M-c_k+\tfrac12)\big)(1-p_U)^{n_u}.$$

Only candidates with $U_k\le\varepsilon$ survive, and the planner minimises

$$J(\pi)=\frac{\|p_T-p_g\|}{L_h}+w_t\,T+w_{\text{lat}}|\Delta y|+w_z|\Delta z|+w_U\,U(\pi)$$

over them. The probability reported for calibration uses a soft version of the same computation: each sample contributes $\Phi\big((r_A-d_{\min})/\sigma\big)$, with $\sigma$ from pose and observation noise.

### Independent supervisor

Before a command is executed, the supervisor checks the first control interval plus the braking distance $d_{\text{stop}}=v^2/(2a_{\max})+v\,t_{\text{react}}$ against **verified** obstacles only (observed points and trunks), and treats unknown voxels on that segment as blocking:

$$h(x)=d_{\text{verified}}(x)-d_{\text{stop}}(x)-r_{\text{margin}}\ \ge 0.$$

If the cheapest candidate fails, it tries the next one. If none passes, or if $\Pi_{\text{safe}}=\varnothing$, the vehicle brakes and hovers while yawing to look around. When the vehicle is within 0.1 m of the belief's collision radius, a **retreat** move that strictly increases verified clearance is allowed. There is no fallback to the least-bad trajectory.

## Algorithm 1: the closed loop

`navigation.run_episode` runs this loop every 0.5 s:

```mermaid
flowchart TD
    A[observation o_t] --> B[trunk-anchored localization<br/>T̂_t, P_t]
    B --> C[detect branches, carve free / unknown,<br/>update detection memory]
    C --> D[fragments → MDN ensemble →<br/>M posterior samples G⁽ᵐ⁾]
    D --> E[42 candidate trajectories]
    E --> F[belief risk U_k per candidate]
    F --> G{any U_k ≤ ε ?}
    G -- yes --> H{ambiguous corridor?<br/>best U_k > ε/2}
    G -- no --> S[score sensing maneuvers Q_view]
    H -- yes --> S
    H -- no --> J[minimise J over safe set]
    S --> K{best Q_view > 0.08<br/>and maneuver safe?}
    K -- yes --> M[execute sensing maneuver a★]
    K -- no --> J2{safe set empty?}
    J2 -- yes --> R[brake / hover / retreat]
    J2 -- no --> J
    J --> V[supervisor: verified clearance<br/>+ braking distance, unknown blocks]
    V -- pass --> X[execute first interval]
    V -- fail --> R
    M --> N[o_t+1]
    X --> N
    R --> N
```

An episode ends on reaching the goal (onboard estimate within 0.6 m, true position within 1.5 m), on collision, after 14 consecutive steps without progress, or after 100 steps.

## Parameters

| Symbol | Meaning | Value | Where |
|---|---|---|---|
| $\varepsilon$ | chance-constraint level | 0.10 | `NavParams.eps` |
| $\delta$ | confidence of the screening bound | 0.20 | `NavParams.delta` |
| $p_U$ | unknown-space occupancy floor per voxel | 0.012 | `NavParams.p_U` |
| $r_A$ | vehicle envelope radius (sphere) | 0.20 m | `NavParams.r_A` |
| $r_0,\ \beta,\ \Delta t_{\text{react}}$ | inflation terms | 0.03 m, 0.10, 0.12 s | `inflation_radius` call |
| $M$ | posterior samples | 16 | `BASE["M"]` |
| $K,\ E$ | mixture components, ensemble members | 3, 3 | `CompletionEnsemble` |
| $\eta_d,\eta_e,\eta_r$ | maneuver cost weights | 0.12 /m, 0.05, 2.0 | `plan_active` |
| $v_{\max}$, $\Delta t$ | max speed, replanning interval | 1.3 m/s, 0.5 s | `NavParams` |
| $L_h$ | lookahead | 3.0 m | `NavParams.lookahead` |
| $f$, FOV, range | stereo focal length, field of view, range | 320 px, 90°×70°, 8 m | `SensorModel` |
| $w_0$ | 50 % detectable branch width (THICKET) | 1.6 px (flight), 1.5 px (E1) | `BASE`, `P_METHODS` |
| voxel size | three-state map resolution | 0.20 m | `VoxelMap` |
| $W$ | localization window | 6 poses | `TrunkAnchoredEstimator` |

## How this implementation differs from the paper

The lab implements the method's structure and decision logic faithfully, but several learned or hardware-specific components are replaced by simpler stand-ins so that everything runs on a CPU in seconds:

- **Encoder.** The paper's stereo CNN backbone, thin-branch head and selective state-space recurrence are replaced by the analytic detection model above. The quality of each perception method is set by its $w_0$ rather than learned.
- **Fragment grouping.** Detections are grouped into fragments using the simulator's branch identities. A real system has to solve this association from images.
- **Graph decoder.** The completion network works end by end (one mixture per dangling end) rather than as a single autoregressive decoder over the whole graph. It is trained with the mixture likelihood only; the control-aware weighting $w_\pi(x)$ of the paper's loss is not used.
- **Observation model.** $p_\psi$ is a geometric visibility prediction, not a learned network.
- **Localization** runs in SE(2) with known altitude and uses trunk range-bearing factors; there are no stereo feature factors.
- **Vehicle envelope** is a sphere rather than the full rotor geometry.
- **Trajectory generator** is a fixed Bézier lattice, not a learned or diffusion-based generator.
- **Supervisor** is a verified-clearance check with speed fallback and brake, not a QP-based control barrier function filter.
- **No distillation** to embedded students; latency is measured in Python on a CPU.
