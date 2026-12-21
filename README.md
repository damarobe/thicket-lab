<div align="center">

# THICKET Lab

**Topology-aware hidden-branch beliefs and counterfactual active perception for risk-constrained UAV navigation in dense forests**

An interactive implementation of the THICKET method with a simulation replication of its experiments

[![CI](https://github.com/damarobe/thicket-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/damarobe/thicket-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-MDN%20ensemble-EE4C2C?logo=pytorch&logoColor=white)
![WebGL](https://img.shields.io/badge/WebGL-3D%20viewer-990000?logo=webgl&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-3ddc97.svg)](LICENSE)

<img src="docs/images/flight_replay.gif" width="760" alt="Closed-loop THICKET flight through a simulated forest: candidate trajectories, posterior branch hypotheses and the chosen path">

</div>

---

A quadrotor flying under a forest canopy has to deal with branches that are about as thin as the stereo matching error, foliage that hides the woody structure behind it, and odometry that drifts once GNSS drops out. THICKET does not try to reconstruct every branch. It keeps several hypotheses for the parts of the forest it has not seen, refuses to treat unseen space as free, and spends sensing effort only on the ambiguities that would change its next flight decision.

This repository is a working version of that pipeline. A FastAPI + PyTorch backend runs all six stages of the method on a procedural forest with known ground truth. A browser frontend (HTML5, CSS3, vanilla JavaScript, a custom WebGL renderer and Plotly.js) lets you look inside each stage and re-run the study's experiments against the values in the manuscript.

## Contents

- [How THICKET works](#how-thicket-works)
- [Installation](#installation)
- [Tutorial: a 15-minute tour](#tutorial-a-15-minute-tour)
- [Replication results](#replication-results)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Citing](#citing) · [License](#license) · [Acknowledgements](#acknowledgements)

## How THICKET works

<img src="docs/images/pipeline.svg" width="100%" alt="THICKET pipeline: six stages around a shared belief">

The method has six stages built around one shared belief $b_t = \big(q_\theta(\mathcal G_t \mid o_{1:t}),\ q(x_t),\ m^{\text{seen}}_t\big)$: a distribution over branch graphs, a distribution over the vehicle pose, and a map of which space has actually been observed.

| Stage | What it does | Where to see it in the app |
|---|---|---|
| 1. Partially observable forest | Defines the decision event $C(\pi,G,\xi)=\mathbf 1\{\mathcal V(\pi;\xi)\cap\mathcal O(G)\neq\varnothing\}$: does the vehicle's swept volume touch a branch tube? | Forest Belief |
| 2. Multimodal sensing | Stereo detection whose success depends on the branch's width in pixels, depth holes, and ray casting into a three-state map (free / occupied / unknown) | Forest Belief |
| 3. Branch-graph posterior | A PyTorch mixture-density ensemble proposes continuations of every branch fragment that ends in unknown space; connectivity and taper priors shape them; unknown space gets an occupancy floor $p_U$ | Forest Belief, Model Training |
| 4. Trunk-anchored localization | Sliding-window robust optimisation over odometry and trunk observations; ambiguous trunk matches are rejected; pose covariance inflates the clearance radius | Localization |
| 5. Counterfactual active perception | Scores short, safe sensing maneuvers by how much they reduce entropy about branches that could cross the planned corridor | Active Perception |
| 6. Chance-constrained planning | Keeps only candidate trajectories whose collision probability has a conservative upper bound below $\varepsilon$; an independent supervisor can still brake, hover or retreat | Closed-Loop Flight |

**Hidden branches are sampled.** When a branch disappears behind foliage, the decoder samples several continuations and the planner checks trajectories against all of them. A region the sensor never measured is not treated as free.

<img src="docs/images/belief_concept.svg" width="100%" alt="Observed fragment, occluded region, three posterior hypotheses and the planned corridor">

**Sensing is aimed at the next decision.** Information gain is computed over the graph edges that can intersect the reachable corridor, so a small side-step that separates two hypotheses in front of the vehicle beats a maneuver that reveals a large empty volume.

<img src="docs/images/active_concept.svg" width="100%" alt="Top-down view: an occluding trunk hides a collision-critical hypothesis; a side-step reveals it">

The full derivation, with every equation mapped to the function that implements it, is in [docs/METHOD.md](docs/METHOD.md).

## Installation

You need Python 3.10–3.13. The app runs on CPU; a GPU is not used.

```bash
git clone https://github.com/damarobe/thicket-lab.git
cd thicket-lab
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py                        # opens http://127.0.0.1:8000
```

On a machine without a CUDA GPU, the CPU build of PyTorch is a much smaller download:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Launcher options:

```bash
python run.py --port 8080 --no-browser          # different port, don't open a browser
python run.py --host 0.0.0.0                    # serve to other machines on your network
uvicorn backend.main:app --reload               # development mode
```

With Docker:

```bash
docker build -t thicket-lab .
docker run --rm -p 8000:8000 thicket-lab
```

The repository includes a trained completion model (`models/completion_mdn.pt`) and a full replication run (`results/replication.json`), so every view shows results on first launch. Plotly is stored in `frontend/vendor/`, so the app works without internet access.

## Tutorial: a 15-minute tour

Each step below uses one view of the app. The [user guide](docs/USER_GUIDE.md) describes every control.

### 1. Look at what the drone can and cannot see

Open **Forest Belief** and press **Generate & infer**. The app builds a forest, flies a short stereo sweep and samples the branch-graph posterior.

<img src="docs/images/belief.png" width="100%" alt="Forest Belief view">

Ground-truth branch points are coloured by what happened to them: green were detected, amber were in view but too thin to resolve, red were hidden behind foliage or trunks, grey were outside the field of view. The multicoloured strands are posterior samples, one colour per sample $G^{(m)}$. Yellow and blue dots mark fragment ends that stop in unknown space, where the decoder proposed continuations.

The panel on the right reports the perception metrics for this one scene, the floored occupancy $\tilde p(x)$ at flight altitude, and the epistemic and aleatoric uncertainty of each fragment end.

Try this:
- Drag **Occlusion** to 2.4 and regenerate. The red share grows and the unknown region in the occupancy slice expands.
- Switch **Perception method** to *Graph completion, no uncertainty*. You get one continuation per end instead of a spread, and the critical false-negative count usually rises.
- Drop **Branch thickness** to 0.6. Most thin branches turn amber: they are in view and still not detected.

### 2. Choose a view that resolves the ambiguity

Open **Active Perception** and press **Score sensing maneuvers**. The app scores seven candidate maneuvers (four yaw turns, two side-steps, one climb) with

$$Q_{\text{view}}(a)=\widehat{\mathrm{IG}}_{\mathcal C}(a)-\eta_d\,d(a)-\eta_e\,E(a)-\eta_r\,\widehat{\mathrm{Risk}}(a).$$

<img src="docs/images/active_executed.png" width="100%" alt="Active Perception view after executing the best maneuver">

The 3D view shows the corridor in amber, the collision-critical hypotheses in colour, and a frustum per maneuver (green for the best, blue for feasible, red for rejected). **Execute best & re-observe** flies the maneuver, takes a new stereo frame, rebuilds the posterior and reports the change in corridor entropy. In the screenshot a right side-step lowered it from 1.80 to 1.34 bits and raised thin-branch recall from 0.30 to 0.58.

Move the **Lateral offset** slider to aim the corridor at a different gap, and the ranking of maneuvers changes with it.

### 3. Watch localization drift and recover

Open **Localization**. Four estimators run on the same weaving path with identical odometry noise: VIO alone, trunk anchoring with naive association, THICKET's robust trunk anchoring with ambiguity rejection, and a LiDAR-inertial reference.

<img src="docs/images/localization.png" width="100%" alt="Localization view">

The shaded band is a landmark blackout during which no trunks are visible. The lower-left plot shows the pose standard deviation and the clearance inflation it causes,

$$r_{\text{inflate}}(\tau)=r_0+z_{1-\beta}\sqrt{n_\tau^\top P_p(\tau)\,n_\tau}+v_\tau\,\Delta t_{\text{react}}.$$

Raise **Perturbation rate** or lengthen the blackout to see how the planner's safety margin grows with pose uncertainty.

### 4. Fly a closed-loop mission

Open **Closed-Loop Flight**, keep *THICKET full* and press **Fly episode**. The replay runs Algorithm 1 step by step.

<img src="docs/images/flight.png" width="100%" alt="Closed-Loop Flight view">

The HUD shows the mode (goal, sense, hover, brake or retreat), the best candidate's belief risk against $\varepsilon = 0.10$, the number of candidates that passed the chance constraint, and the current collision radius $R = r_A + r_{\text{inflate}}$. Click any point in the charts to jump to that step.

Compare methods on the same seed: *Reproduced seVAE-ORACLE* uses only the last few frames and no unknown-space handling, so it often flies into a branch it never detected; THICKET slows down, looks, or stops instead. The **Ablation** list removes one THICKET module at a time, and **Stress** applies the robustness conditions (thin branches, depth dropout, low light, wind, sensor misalignment, species shift).

### 5. Retrain the completion decoder

Open **Model Training** and press **Train MDN ensemble**. The app generates forests, hides random stretches of known branches, and trains three bootstrap members of a 3-component mixture density network to predict the hidden part. Training takes about 10–20 s on a laptop CPU.

<img src="docs/images/training.png" width="100%" alt="Model Training view">

The flat PIT histograms and the 90 % interval coverage near 0.9 show that the predicted spread is calibrated. The retrained model replaces the old one in the running server straight away.

### 6. Re-run the study

Open **Replication**. The bundled results load automatically; the buttons start a new run on all CPU cores.

| Mode | Perception scenes | Episodes per configuration | Time on 2 cores |
|---|---|---|---|
| Quick | 8 | 8 | ≈ 5 min |
| Standard | 14 | 16 | ≈ 12 min |
| Full | 24 | 30 | ≈ 25–30 min |

<img src="docs/images/rep_perception.png" width="100%" alt="Replication view, perception table and Fig. 3">

Every table and figure shows the simulator value next to the paper value (toggle **Paper overlay** in the top right). The tabs cover Table I (perception), Table II (navigation), Table III and Fig. 4 (ablation), Fig. 5 (sensitivity), Fig. 6 (robustness), calibration and value of information, localization, and a breakdown of what each method collided with.

## Replication results

**The replication uses a simulated forest, not the NIBIO or WildScenes data or physical flights from the paper.** It follows the paper's experimental design on scenes where the true geometry is known, so the numbers are simulator evidence and are not expected to match the paper one to one. The *field* row is a shifted simulation (wind, depth holes, low light, conifer stands, registration offset), not a field trial. Latency is measured in Python on a CPU, not on the paper's Jetson Orin-class target.

Bundled full run: 24 perception scenes, 30 episodes per navigation configuration.

**Navigation (Table II)**

| Method | Success, sim | Success, paper | Collisions/km, sim | Collisions/km, paper |
|---|---|---|---|---|
| Reproduced seVAE-ORACLE | 43.3 % | 74.0 % | 36.4 | 2.50 |
| Enhanced 2026-style baseline | 60.0 % | 85.0 % | 13.8 | 1.35 |
| LiDAR + occupancy MPC | 70.0 % | 82.0 % | 15.2 | 1.58 |
| THICKET without active sensing | 90.0 % | 87.0 % | 1.42 | 1.11 |
| THICKET full | 86.7 % | 93.0 % | 2.85 | 0.45 |

**Perception (Table I), selected columns**

| Method | Thin recall, sim (paper) | Edge F₁, sim (paper) | Critical FN, sim (paper) |
|---|---|---|---|
| RGB segmentation | 0.058 (0.583) | — | 0.479 (0.287) |
| Topology-aware segmentation | 0.168 (0.748) | 0.555 (0.737) | 0.338 (0.174) |
| Deterministic graph completion | 0.322 (0.782) | 0.650 (0.798) | 0.324 (0.143) |
| THICKET stochastic posterior | 0.337 (0.843) | 0.661 (0.846) | 0.099 (0.096) |

What agrees with the paper:
- the ranking of methods on mission success, from seVAE-ORACLE up to THICKET;
- a large cut in collisions against the 2026-style baseline (79 % in the simulator, 67 % in the paper);
- the drop in collision-critical false negatives from deterministic to stochastic completion;
- removing the unknown-space mask has the largest effect on critical false negatives during flight (0.071 → 0.280);
- a positive realised value of information (0.148 per sensing decision; paper 0.184).

What does not:
- active sensing does not raise success here (86.7 % with it, 90.0 % without; the 95 % intervals are about ±12 points);
- the stochastic posterior is better on coverage-type metrics but worse on mIoU and Chamfer distance than deterministic completion;
- absolute thin-branch recall is much lower, because a simulated 640 px, 90° stereo pair cannot resolve 4–10 mm branches beyond a few metres;
- absolute collision rates are 3–15× higher than reported;
- the calibration gap is not reproduced (ECE 0.053 vs 0.056 for the deterministic variant).

[docs/REPLICATION.md](docs/REPLICATION.md) has the protocol, every table, and the figures.

## Repository layout

```
thicket-lab/
├── run.py                       launcher (uvicorn)
├── backend/
│   ├── main.py                  FastAPI app, REST API, background jobs
│   └── thicket/
│       ├── forest.py            procedural forest, sensor models, ray casting, voxel map
│       ├── posterior.py         PyTorch MDN ensemble, fragments, branch-graph posterior
│       ├── localization.py      trunk-anchored sliding-window estimator (E3)
│       ├── navigation.py        active perception, risk screening, supervisor, Algorithm 1
│       ├── experiments.py       E1–E7 replication engine
│       └── paper_reference.py   values reported in the manuscript
├── frontend/
│   ├── index.html
│   ├── css/style.css
│   ├── js/gl.js                 WebGL renderer: point sprites, lines, lit meshes, orbit camera
│   ├── js/core.js               API client, background jobs, Plotly theme, router, overview
│   ├── js/belief.js             Forest Belief and Active Perception views
│   ├── js/loc_nav.js            Localization, Closed-Loop Flight and Model Training views
│   ├── js/study.js              Replication and Runtime views
│   └── vendor/plotly.min.js
├── models/completion_mdn.pt     trained completion ensemble
├── results/replication.json     bundled full replication run
├── tests/                       pytest smoke tests (run in CI)
└── docs/                        method, user guide, replication, API, images
```

## Documentation

| Document | Contents |
|---|---|
| [docs/METHOD.md](docs/METHOD.md) | The method stage by stage, with equations, parameters and the code that implements each part; where this implementation simplifies the paper |
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | Every view and control, with experiments to try |
| [docs/REPLICATION.md](docs/REPLICATION.md) | Experimental protocol, full results tables and figures, running replications from the command line |
| [docs/API.md](docs/API.md) | REST endpoints with request fields and `curl` examples; interactive docs at `/docs` |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Development setup, tests, conventions |

## Citing

If you use this software, please cite it with the metadata in [CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button) and cite the THICKET manuscript:

> R. Maskeliūnas, A. Kurti, R. Damaševičius, "Topology-Aware Hidden-Branch Beliefs and Counterfactual Active Perception for Risk-Constrained UAV Navigation in Dense Forests," manuscript.

## License

MIT, see [LICENSE](LICENSE). The bundled Plotly.js is MIT-licensed by Plotly, Inc.

## Acknowledgements

This research was funded by the Horizon Europe Framework Programme (HORIZON), call Teaming for Excellence (HORIZON-WIDERA-2022-ACCESS-01-two-stage), Creation of the centre of excellence in smart forestry "Forest 4.0", No. 101059985.

Centre of Real-Time Computer Systems, Kaunas University of Technology · Department of Computer Science and Media Technology, Linnaeus University.
