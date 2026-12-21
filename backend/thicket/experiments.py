"""Replication engine: E1-E2 perception/topology, E3 localization, E4-E5
navigation + ablation, sensitivity, E6 robustness and calibration, E7 runtime.
All numbers are computed from the simulator; paper values live in paper_reference.py.
"""
from __future__ import annotations

import os
import json
import time
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import numpy as np
from scipy.spatial import cKDTree

from .forest import SceneConfig, SensorModel, generate_scene, detect, carve, VoxelMap, in_fov, trunk_visible, UNKNOWN
from .posterior import DetectionMemory, extract_fragments, PosteriorBuilder, Posterior, topo_bridge, get_model
from . import navigation as nav
from .localization import localization_run
from .paper_reference import PAPER

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, "results", "replication.json")

# ---------------------------------------------------------------------------
# E1-E2 perception and topology
# ---------------------------------------------------------------------------

P_METHODS = {
    "rgb": dict(label="RGB segmentation baseline", w0=2.6, noise_mult=1.6, completion=None, has3d=False, edges=False, unknown=False),
    "semdepth": dict(label="Semantic depth encoder", w0=2.1, noise_mult=1.0, completion=None, has3d=True, edges=False, unknown=False),
    "topo": dict(label="Topology-aware branch reproduction", w0=1.8, noise_mult=1.0, completion="bridge", has3d=False, edges=True, unknown=False),
    "det": dict(label="Graph completion, no uncertainty", w0=1.5, noise_mult=1.0, completion="mdn", diversity=False, has3d=True, edges=True, unknown=False),
    "thicket": dict(label="THICKET: stochastic graph posterior", w0=1.5, noise_mult=1.0, completion="mdn", diversity=True, has3d=True, edges=True, unknown=True),
}
TOL, TOL_SK, TAU = 0.06, 0.035, 0.125
VIEWS = [(0.6, 0.0), (1.3, 0.15), (2.0, -0.15), (2.7, 0.0)]
REGION = dict(x=(1.8, 6.5), y=(-3.0, 3.0), z=(0.8, 3.6))
CORR_R = 0.55


def _region_mask(P):
    return ((P[:, 0] > REGION["x"][0]) & (P[:, 0] < REGION["x"][1]) & (P[:, 1] > REGION["y"][0]) &
            (P[:, 1] < REGION["y"][1]) & (P[:, 2] > REGION["z"][0]) & (P[:, 2] < REGION["z"][1]))


def perceive(scene, mcfg, seed, ens, M=16, return_state=False, views=None, hole=0.04):
    rng = np.random.default_rng(seed)
    sensor = SensorModel(w0=mcfg["w0"], hole_rate=hole)
    sensor.noise0 *= mcfg["noise_mult"]
    sensor.noise2 *= mcfg["noise_mult"]
    vmap = VoxelMap(scene.cfg)
    mem = DetectionMemory(len(scene.pts))
    covered = np.zeros(len(scene.pts), bool)
    observable = np.zeros(len(scene.pts), bool)
    state_last = None
    views = views or VIEWS
    cam = None
    for k, (x, y) in enumerate(views):
        cam = np.array([x, y, 2.0])
        yaw = float(rng.normal(0, 0.06))
        det, obs, st = detect(scene, cam, yaw, sensor, rng)
        mem.update(det, obs, k)
        carve(vmap, scene, cam, cam, yaw, sensor, rng, nh=60, nv=40)
        covered |= st >= 1
        observable |= st >= 2
        state_last = st
    tv = trunk_visible(scene, cam, 0.0, sensor)
    tk = scene.trunks[tv]
    act = mem.active(len(views))
    frags = extract_fragments(scene, act, mem.pos)
    if mcfg["completion"] == "mdn":
        b = PosteriorBuilder(ens, M=M, connectivity=mcfg.get("connectivity", True), diversity=mcfg["diversity"])
        post = b.build(scene, frags, vmap, tk, rng, complete=True, cam=cam, w0=sensor.w0)
    else:
        obs_pts = np.concatenate([f["pts"] for f in frags]) if frags else np.zeros((0, 3))
        obs_r = np.concatenate([f["r"] for f in frags]) if frags else np.zeros(0)
        post = Posterior(obs_pts, obs_r, 1)
        if mcfg["completion"] == "bridge":
            bp, br, dropped = topo_bridge(frags)
            keep_f = [f for i, f in enumerate(frags) if i not in dropped]
            obs_pts = np.concatenate([f["pts"] for f in keep_f]) if keep_f else np.zeros((0, 3))
            obs_r = np.concatenate([f["r"] for f in keep_f]) if keep_f else np.zeros(0)
            post = Posterior(obs_pts, obs_r, 1)
            post.finalize(bp, br, [np.zeros(len(p), int) for p in bp], [np.full(len(p), i) for i, p in enumerate(bp)])
            frags = keep_f
        else:
            post.finalize([], [], [], [])
    res = {"post": post, "frags": frags, "vmap": vmap, "covered": covered, "observable": observable}
    if return_state:
        res["state"] = state_last
        res["cam"] = cam
        res["trunks_known"] = tk
    return res


def perception_metrics(scene, mcfg, R):
    post, frags, vmap = R["post"], R["frags"], R["vmap"]
    gm = _region_mask(scene.pts) & R["covered"]
    gi = np.where(gm)[0]
    if len(gi) < 20:
        return None
    G = scene.pts[gi]
    gr = scene.pt_r[gi]
    gt_tree = cKDTree(scene.pts)
    p_gt = post.p_occ(G, tol=TOL)
    rec = p_gt >= TAU
    dmm = gr * 2000
    bins = {"4-10": dmm < 10, "10-20": (dmm >= 10) & (dmm < 20), ">20": dmm >= 20}
    # posterior point estimate (consensus support, p_occ >= 0.5) for point-estimate metrics;
    # coverage metrics (recall, thin recall, edges, critical FN) use the posterior support at TAU
    parts = []
    if len(post.obs_pts):
        parts.append(post.obs_pts[_region_mask(post.obs_pts)])
    if len(post.hyp_pts):
        hm = _region_mask(post.hyp_pts)
        H = post.hyp_pts[hm]
        if len(H):
            H = H[post.p_occ(H, tol=TOL * 0.5) >= 0.5]
            if len(H) > 4000:
                H = H[np.random.default_rng(0).choice(len(H), 4000, replace=False)]
            parts.append(H)
    Pp = np.concatenate(parts) if parts and sum(len(x) for x in parts) else np.zeros((0, 3))
    Pw = np.ones(len(Pp))
    if len(Pp):
        dpg, _ = gt_tree.query(Pp)
        prec = float(np.mean(dpg < TOL))
        prec_sk = float(np.mean(dpg < TOL_SK))
    else:
        dpg = np.zeros(0)
        prec = prec_sk = 0.0
    rec_pt = post.p_occ(G, tol=TOL) >= 0.5
    recall = float(rec_pt.mean())
    iou_br = 1.0 / (1.0 / max(prec, 1e-6) + 1.0 / max(recall, 1e-6) - 1.0) if prec > 0 and recall > 0 else 0.0
    # background IoU in the confusion band around structure
    rng = np.random.default_rng(scene.cfg.seed + 77)
    B = np.column_stack([rng.uniform(*REGION["x"], 6000), rng.uniform(*REGION["y"], 6000), rng.uniform(*REGION["z"], 6000)])
    dgt, _ = gt_tree.query(B)
    dpr = cKDTree(Pp).query(B)[0] if len(Pp) else np.full(len(B), 9.0)
    band = np.minimum(dgt, dpr) < 0.3
    B, dgt = B[band], dgt[band]
    gt_bg = dgt > TOL
    pred_bg = post.p_occ(B, tol=TOL) < 0.5
    iou_bg = float(np.sum(gt_bg & pred_bg) / max(np.sum(gt_bg | pred_bg), 1))
    miou = 0.5 * (iou_br + iou_bg)
    rec_sk = float((post.p_occ(G, tol=TOL_SK) >= 0.5).mean())
    f1_sk = 2 * prec_sk * rec_sk / max(prec_sk + rec_sk, 1e-9)
    out = {"mIoU": miou, "thin_recall": float(rec[bins["4-10"]].mean()) if bins["4-10"].any() else np.nan,
           "skel_F1": f1_sk, "precision": prec, "recall": recall, "coverage": float(rec.mean()),
           "bins": {k: (float(rec[v].mean()) if v.any() else np.nan) for k, v in bins.items()},
           "bin_counts": {k: int(v.sum()) for k, v in bins.items()}}
    # 3D chamfer on physically observable ground truth
    if mcfg["has3d"] and len(Pp):
        obs_g = scene.pts[np.where(gm & R["observable"])[0]]
        if len(obs_g):
            a = float(np.sum(Pw * np.minimum(dpg, 0.3)) / np.sum(Pw))
            b = float(np.mean(np.minimum(cKDTree(Pp).query(obs_g)[0], 0.3)))
            out["CD_cm"] = 50.0 * (a + b)
    # edge-level F1
    if mcfg["edges"]:
        ge = scene.pt_edge[gi]
        tp_e, n_e = 0, 0
        for e in np.unique(ge):
            s = ge == e
            if s.sum() < 6:
                continue
            n_e += 1
            tp_e += rec[s].mean() >= 0.5
        corr, tot = 0.0, 0
        for f in frags:
            if len(f["pts"]) < 3 or not _region_mask(f["pts"]).any():
                continue
            tot += 1
            corr += float(np.mean(gt_tree.query(f["pts"])[0] < TOL) >= 0.5)
        if len(post.hyp_pts):
            hm = _region_mask(post.hyp_pts)
            dh = gt_tree.query(post.hyp_pts)[0] < TOL
            for g in np.unique(post.hyp_g[hm]):
                sel = post.hyp_g == g
                ms = post.hyp_m[sel]
                ok = []
                for m in np.unique(ms):
                    ok.append(float(np.mean(dh[sel][ms == m]) >= 0.5))
                frac = len(np.unique(ms)) / post.M
                tot += frac
                corr += frac * float(np.mean(ok))
        pe = corr / max(tot, 1e-9)
        re_ = tp_e / max(n_e, 1)
        out["edge_F1"] = 2 * pe * re_ / max(pe + re_, 1e-9)
    # collision-critical false negatives in the prospective corridor
    a0 = np.array([REGION["x"][0], 0, 2.0])
    a1 = np.array([REGION["x"][1], 0, 2.0])
    v = a1 - a0
    tt = np.clip(((G - a0) @ v) / (v @ v), 0, 1)
    dax = np.linalg.norm(G - (a0 + tt[:, None] * v), axis=1) - gr
    inc = dax < CORR_R
    missed = total = 0
    if inc.any():
        pc = post.p_occ(G[inc], tol=0.08)
        if mcfg["unknown"]:
            pc = np.maximum(pc, (vmap.query(G[inc]) == UNKNOWN).astype(float))
        ge = scene.pt_edge[gi][inc]
        for e in np.unique(ge):
            total += 1
            missed += not np.any(pc[ge == e] >= TAU)
    out["crit_missed"], out["crit_total"] = int(missed), int(total)
    return out


def _agg(vals):
    v = np.array([x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))], float)
    if len(v) == 0:
        return None
    return {"mean": float(v.mean()), "ci": float(1.96 * v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0,
            "n": int(len(v))}


def perception_suite(n_scenes=12, seed0=5000, progress=None, foliage_scale=1.0, methods=None):
    ens = get_model()
    methods = methods or list(P_METHODS.keys())
    per = {m: [] for m in methods}
    for i in range(n_scenes):
        sc = generate_scene(SceneConfig(seed=seed0 + i, foliage_scale=foliage_scale))
        for m in methods:
            R = perceive(sc, P_METHODS[m], seed=seed0 + i, ens=ens)
            met = perception_metrics(sc, P_METHODS[m], R)
            if met:
                per[m].append(met)
        if progress:
            progress((i + 1) / n_scenes)
    out = {}
    for m in methods:
        L = per[m]
        res = {"label": P_METHODS[m]["label"]}
        for k in ("mIoU", "thin_recall", "skel_F1", "CD_cm", "edge_F1", "precision", "recall", "coverage"):
            res[k] = _agg([x.get(k) for x in L])
        tot = sum(x["crit_total"] for x in L)
        mis = sum(x["crit_missed"] for x in L)
        rates = [x["crit_missed"] / x["crit_total"] for x in L if x["crit_total"]]
        res["crit_FN"] = {"mean": mis / max(tot, 1), "ci": _agg(rates)["ci"] if rates else 0.0, "n": tot}
        res["bins"] = {b: _agg([x["bins"][b] for x in L]) for b in ("4-10", "10-20", ">20")}
        out[m] = res
    return out


def occlusion_suite(n_scenes=8, seed0=6000, progress=None):
    levels = {"Low": 0.5, "Moderate": 1.0, "High": 1.6, "Extreme": 2.4}
    out = {}
    for j, (name, fs) in enumerate(levels.items()):
        def pg(f, j=j):
            if progress:
                progress((j + f) / len(levels))
        r = perception_suite(n_scenes, seed0 + 100 * j, pg, foliage_scale=fs, methods=["rgb", "det", "thicket"])
        out[name] = {m: r[m]["crit_FN"] for m in r}
    return out


# ---------------------------------------------------------------------------
# Navigation suites (process pool)
# ---------------------------------------------------------------------------

def _episode_job(args):
    key, mname, overrides, stress, seed = args
    ens = get_model()
    cfg = nav.method_cfg(mname, overrides)
    o = nav.run_episode(nav.scene_for(7000 + seed, stress), cfg, ens, seed=seed, stress=stress)
    keep = {k: o[k] for k in ("success", "collision", "timeout", "steps", "dist", "view_move", "stops", "maneuvers",
                              "crit_total", "crit_missed", "voi", "time_s", "p95_ms")}
    keep["calib"] = o["calib"]
    keep["lat"] = o["lat"]
    keep["stage"] = o["stage"]
    keep["goal_error"] = o.get("goal_error")
    keep["collision_info"] = o.get("collision_info")
    return key, keep


def run_jobs(jobs, progress=None, workers=None):
    workers = workers or max(1, min(4, os.cpu_count() or 1))
    res = {}
    done = 0
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        futs = [ex.submit(_episode_job, j) for j in jobs]
        for f in as_completed(futs):
            key, o = f.result()
            res.setdefault(key, []).append(o)
            done += 1
            if progress:
                progress(done / len(jobs))
    return res


def summarize_nav(eps):
    n = len(eps)
    dist_km = sum(e["dist"] for e in eps) / 1000.0
    succ = [e for e in eps if e["success"]]
    lat = np.concatenate([np.array(e["lat"]) for e in eps]) * 1000
    voi = [v for e in eps for v in e["voi"]]
    ct = sum(e["crit_total"] for e in eps)
    cm = sum(e["crit_missed"] for e in eps)
    steps = sum(e["steps"] for e in eps)
    sr = np.mean([e["success"] for e in eps])
    return {
        "n": n,
        "success": float(sr),
        "success_ci": float(1.96 * math.sqrt(max(sr * (1 - sr), 1e-9) / n)),
        "collision_rate": float(np.mean([e["collision"] for e in eps])),
        "timeout_rate": float(np.mean([e["timeout"] for e in eps])),
        "coll_per_km": float(sum(e["collision"] for e in eps) / max(dist_km, 1e-9)),
        "time_s": float(np.mean([e["time_s"] for e in succ])) if succ else None,
        "time_sd": float(np.std([e["time_s"] for e in succ])) if succ else None,
        "time_all_s": float(np.mean([e["time_s"] for e in eps])),
        "view_move_m": float(np.mean([e["view_move"] for e in eps])),
        "view_move_sd": float(np.std([e["view_move"] for e in eps])),
        "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
        "p99_ms": float(np.percentile(lat, 99)),
        "stop_rate": float(sum(e["stops"] for e in eps) / max(steps, 1)),
        "crit_FN": float(cm / max(ct, 1)),
        "voi": float(np.mean(voi)) if voi else 0.0, "n_maneuvers": int(len(voi)),
        "distance_km": float(dist_km),
    }


def calibration(eps, bins=np.array([0, 0.02, 0.05, 0.08, 0.12, 0.2, 0.3, 0.45, 0.65, 1.0001])):
    pairs = np.array([c for e in eps for c in e["calib"]], float).reshape(-1, 2)
    if len(pairs) == 0:
        return None
    p, y = pairs[:, 0], pairs[:, 1]
    rel = []
    ece = 0.0
    for a, b in zip(bins[:-1], bins[1:]):
        m = (p >= a) & (p < b)
        if m.sum() >= 5:
            rel.append({"conf": float(p[m].mean()), "acc": float(y[m].mean()), "n": int(m.sum())})
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    order = np.argsort(p + 1e-9 * np.random.default_rng(0).random(len(p)))
    cov, risk = [], []
    for c in np.linspace(0.1, 1.0, 10):
        k = max(1, int(round(c * len(p))))
        acc = order[:k]
        cov.append(float(c))
        risk.append(float(5.0 * y[acc].mean() / (1 + 4.0 * y[acc].mean())))   # cost-weighted, c_FN = 5
    brier = float(np.mean((p - y) ** 2))
    return {"ece": float(ece), "brier": brier, "reliability": rel, "coverage": cov, "risk": risk,
            "n": int(len(p)), "base_rate": float(y.mean())}


def runtime_profile(eps):
    out = {}
    for st in ("localize", "perceive", "posterior", "plan", "active", "supervise"):
        v = np.concatenate([np.array(e["stage"][st]) for e in eps]) * 1000
        out[st] = {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)),
                   "p99": float(np.percentile(v, 99)), "mean": float(v.mean())}
    lat = np.concatenate([np.array(e["lat"]) for e in eps]) * 1000
    out["total"] = {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
                    "p99": float(np.percentile(lat, 99)), "mean": float(lat.mean())}
    out["hist"] = np.histogram(lat, bins=30)[0].tolist()
    out["hist_edges"] = np.histogram(lat, bins=30)[1].tolist()
    return out


# ---------------------------------------------------------------------------
# Full replication
# ---------------------------------------------------------------------------

MODES = {"quick": dict(n_percep=8, n_occ=5, n_nav=8, n_loc=3),
         "standard": dict(n_percep=14, n_occ=8, n_nav=16, n_loc=5),
         "full": dict(n_percep=24, n_occ=12, n_nav=30, n_loc=8)}


def replicate(mode="quick", progress=None, sections=None, workers=None):
    cfg = MODES[mode]
    sections = sections or ["perception", "occlusion", "localization", "navigation", "ablation", "robustness"]
    t0 = time.time()
    weights = {"perception": 1.0, "occlusion": 1.2, "localization": 0.3, "navigation": 3.0, "ablation": 3.0,
               "robustness": 3.0}
    tot = sum(weights[s] for s in sections)
    acc = [0.0]

    def stage(name):
        base = acc[0]

        def f(x, msg=None):
            if progress:
                progress((base + weights[name] * x) / tot, name)
        return f

    def done(name):
        acc[0] += weights[name]

    res = {"mode": mode, "config": cfg, "paper": PAPER}
    get_model()
    if "perception" in sections:
        res["perception"] = perception_suite(cfg["n_percep"], progress=stage("perception"))
        done("perception")
    if "occlusion" in sections:
        res["occlusion"] = occlusion_suite(cfg["n_occ"], progress=stage("occlusion"))
        done("occlusion")
    if "localization" in sections:
        runs = []
        f = stage("localization")
        for i in range(cfg["n_loc"]):
            sc = generate_scene(nav.scene_for(8000 + i))
            runs.append(localization_run(sc, seed=i))
            f((i + 1) / cfg["n_loc"])
        agg = {}
        for mname in runs[0]["methods"]:
            ms = [r["methods"][mname]["metrics"] for r in runs]
            agg[mname] = {k: _agg([m[k] for m in ms]) for k in ms[0] if ms[0][k] is not None}
        res["localization"] = {"summary": agg, "example": runs[0]}
        done("localization")
    n = cfg["n_nav"]
    jobs = []
    if "navigation" in sections:
        for m in nav.METHODS:
            jobs += [(f"nav:{m}", m, None, {}, s) for s in range(n)]
        jobs += [("nav:field", "thicket", None, nav.FIELD_PROXY, s) for s in range(n)]
    if "ablation" in sections:
        for k, (ov, _) in nav.ABLATIONS.items():
            if k == "full" and "navigation" in sections:
                continue
            jobs += [(f"abl:{k}", "thicket", ov, {}, s) for s in range(n)]
    if "robustness" in sections:
        for k, (st, _) in nav.STRESS.items():
            if k == "nominal" and "navigation" in sections:
                continue
            jobs += [(f"rob:{k}", "thicket", None, st, s) for s in range(n)]
    if jobs:
        names = [s for s in ("navigation", "ablation", "robustness") if s in sections]
        f = stage(names[0])
        span = sum(weights[s] for s in names) / weights[names[0]]
        eps = run_jobs(jobs, lambda x: f(x * span), workers=workers)
        for s in names:
            done(s)
        if "navigation" in sections:
            res["navigation"] = {}
            for m in nav.METHODS:
                res["navigation"][m] = dict(summarize_nav(eps[f"nav:{m}"]), label=nav.METHODS[m]["label"])
            res["navigation"]["field"] = dict(summarize_nav(eps["nav:field"]), label="THICKET full / field proxy (shifted sim.)")
            res["calibration"] = {"thicket": calibration(eps["nav:thicket"])}
            res["runtime"] = runtime_profile(eps["nav:thicket"])
            res["runtime_methods"] = {m: runtime_profile(eps[f"nav:{m}"])["total"] for m in nav.METHODS}
            res["collisions"] = {m: [e["collision_info"] for e in eps[f"nav:{m}"] if e.get("collision_info")]
                                 for m in nav.METHODS}
        if "ablation" in sections:
            res["ablation"] = {}
            for k, (_, lab) in nav.ABLATIONS.items():
                key = "nav:thicket" if (k == "full" and "navigation" in sections) else f"abl:{k}"
                res["ablation"][k] = dict(summarize_nav(eps[key]), label=lab)
            if "abl:no_diversity" in eps:
                res.setdefault("calibration", {})["deterministic"] = calibration(eps["abl:no_diversity"])
        if "robustness" in sections:
            res["robustness"] = {}
            for k, (_, lab) in nav.STRESS.items():
                key = "nav:thicket" if (k == "nominal" and "navigation" in sections) else f"rob:{k}"
                s = summarize_nav(eps[key])
                c = calibration(eps[key])
                res["robustness"][k] = {"label": lab, "coll_per_km": s["coll_per_km"], "ece": c["ece"] if c else None,
                                        "stop_rate": 100 * s["stop_rate"], "success": s["success"]}
    res["elapsed_s"] = time.time() - t0
    res["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return res


def save_results(res, path=RESULTS):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(res, f, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else
                  (o.tolist() if hasattr(o, "tolist") else str(o)))


def load_results(path=RESULTS):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None
