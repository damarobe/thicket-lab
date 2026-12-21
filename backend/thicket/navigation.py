"""Stages (5)-(6): counterfactual active perception, chance-constrained
trajectory screening, independent safety supervisor, and the closed loop
of Algorithm 1. Also hosts the baselines used in Table II.
"""
from __future__ import annotations

import math
import time
from copy import deepcopy
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import beta as beta_dist, norm as norm_dist

from .forest import (SceneConfig, SensorModel, generate_scene, detect, carve, VoxelMap, trunk_visible,
                     segment_occluded, in_fov, UNKNOWN, OCC)
from .posterior import DetectionMemory, extract_fragments, PosteriorBuilder, Posterior, topo_bridge
from .localization import TrunkAnchoredEstimator, Odometry, inflation_radius, trunk_measurements, wrap

# ---------------------------------------------------------------------------
# Method registry
# ---------------------------------------------------------------------------

BASE = dict(sensor="stereo", w0=1.6, window=None, completion="mdn", M=16, connectivity=True, diversity=True,
            unknown=True, supervisor=True, active=True, loc="trunk", inflate=True, bound=True, memory_frames=None)

METHODS = {
    "sevae": dict(BASE, label="Reproduced seVAE-ORACLE", w0=2.4, window=4, completion="none", M=1,
                  diversity=False, connectivity=False, unknown=False, supervisor=False, active=False, loc="vio",
                  inflate=False, bound=False),
    "enh2026": dict(BASE, label="Enhanced 2026-style baseline", w0=2.0, window=8, completion="none", M=1,
                    diversity=False, connectivity=False, unknown=False, supervisor=True, active=False, loc="vins",
                    inflate=True, bound=False),
    "lidar_occ": dict(BASE, label="LiDAR + occupancy MPC", sensor="lidar", window=None, completion="none", M=1,
                      diversity=False, connectivity=False, unknown=False, supervisor=False, active=False, loc="lio",
                      inflate=True, bound=False),
    "thicket_passive": dict(BASE, label="THICKET w/o active sensing", active=False),
    "thicket": dict(BASE, label="THICKET full"),
}

ABLATIONS = {
    "full": ({}, "Full THICKET"),
    "no_connectivity": ({"connectivity": False}, "- graph connectivity prior"),
    "no_diversity": ({"diversity": False, "M": 1, "bound": False}, "- mixture / belief diversity"),
    "no_active": ({"active": False}, "- active-view policy"),
    "no_landmark": ({"loc": "vins"}, "- landmark localization"),
    "no_unknown": ({"unknown": False}, "- unknown-space mask"),
    "no_supervisor": ({"supervisor": False}, "- safety supervisor"),
}

STRESS = {
    "nominal": ({}, "Nominal held-out forest"),
    "thin": ({"radius_scale": 0.6}, "Smallest branch diameter"),
    "dropout": ({"hole_rate": 0.5}, "50% depth dropout"),
    "lowlight": ({"w0_add": 0.8, "noise_mult": 1.8}, "Low-light and motion blur"),
    "wind": ({"wind": 1.0}, "Wind-induced branch motion"),
    "offset": ({"reg_offset": 0.08}, "Stereo-IMU offset"),
    "species": ({"species": "broadleaf", "foliage_scale": 1.25}, "Cross-site / species shift"),
}

FIELD_PROXY = {"wind": 0.45, "hole_rate": 0.22, "w0_add": 0.4, "noise_mult": 1.4, "species": "conifer",
               "reg_offset": 0.03}


def method_cfg(name, overrides=None):
    if name in METHODS:
        c = deepcopy(METHODS[name])
    else:
        c = deepcopy(METHODS["thicket"])
    if overrides:
        c.update(overrides)
    return c


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

class NavParams:
    dt = 0.5
    v_max = 1.3
    r_A = 0.20              # vehicle body+rotor envelope (sphere approximation of the swept set)
    lookahead = 3.0
    n_pts = 14
    eps = 0.10              # chance-constraint level
    delta = 0.2             # confidence for the finite-sample screening bound
    p_U = 0.012             # unknown-space occupancy floor
    a_brake = 2.5
    t_react = 0.12
    max_steps = 100
    stuck_limit = 14
    local_radius = 9.0
    tau = 0.3               # occupancy threshold for "flagged"


P = NavParams()


def make_sensor(m, stress):
    if m["sensor"] == "lidar":
        s = SensorModel(kind="lidar", range_max=12.0, hole_rate=0.02)
    else:
        s = SensorModel(w0=m["w0"])
    s.w0 += stress.get("w0_add", 0.0)
    s.hole_rate = max(s.hole_rate, stress.get("hole_rate", 0.0))
    nm = stress.get("noise_mult", 1.0)
    s.noise0 *= nm
    s.noise2 *= nm
    s.reg_offset = stress.get("reg_offset", 0.0)
    return s


NAV_SCENE = dict(trunk_density=0.09, understory=6, deadwood=3, foliage_scale=0.95, secondary_prob=0.6)


def scene_for(seed, stress=None, base=None):
    stress = stress or {}
    b = dict(NAV_SCENE)
    b.update(base or {})
    cfg = SceneConfig(seed=seed, **b)
    for k in ("radius_scale", "wind", "species", "foliage_scale"):
        if k in stress:
            setattr(cfg, k, stress[k])
    return cfg


# ---------------------------------------------------------------------------
# Trajectories and risk
# ---------------------------------------------------------------------------

def candidates(p, heading, goal, W, L, scale_set=(1.0, 0.55)):
    g = goal - p
    dist = np.linalg.norm(g[:2])
    Lh = min(P.lookahead, max(dist, 0.8))
    gd = np.array([g[0], g[1], 0.0]) / (dist + 1e-9)
    lat = np.array([-gd[1], gd[0], 0.0])
    h = heading / (np.linalg.norm(heading) + 1e-9)
    out, meta = [], []
    lats = (-2.4, -1.6, -0.8, 0.0, 0.8, 1.6, 2.4)
    verts = (-0.5, 0.0, 0.5)
    s = np.linspace(0, 1, P.n_pts)[:, None]
    for lo in lats:
        for vo in verts:
            q = p + gd * Lh + lat * lo * (Lh / P.lookahead) + np.array([0, 0, vo])
            if dist < P.lookahead and lo == 0 and vo == 0:
                q = goal.copy()
            q[2] = np.clip(q[2] + (goal[2] - p[2]) * 0.3, 1.0, 3.6)
            q[0] = np.clip(q[0], 0.3, L - 0.3)
            q[1] = np.clip(q[1], -W / 2 + 0.4, W / 2 - 0.4)
            c = p + h * Lh * 0.35
            pts = (1 - s) ** 2 * p + 2 * (1 - s) * s * c + s ** 2 * q
            for sc in scale_set:
                out.append(pts)
                meta.append((lo, vo, sc))
    return np.array(out), meta


def arc_point(traj, d):
    seg = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    if d >= cum[-1]:
        return traj[-1], cum[-1]
    i = int(np.searchsorted(cum, d) - 1)
    a = (d - cum[i]) / (seg[i] + 1e-9)
    return traj[i] + a * (traj[i + 1] - traj[i]), cum[-1]


def static_distance(X, post: Posterior, trunks_known):
    d = np.full(len(X), np.inf)
    if post.obs_tree is not None:
        dd, ii = post.obs_tree.query(X)
        d = np.minimum(d, dd - post.obs_r[ii])
    if len(trunks_known):
        dx = X[:, None, 0] - trunks_known[None, :, 0]
        dy = X[:, None, 1] - trunks_known[None, :, 1]
        dt = np.sqrt(dx ** 2 + dy ** 2) - trunks_known[None, :, 2]
        d = np.minimum(d, dt.min(1))
    d = np.minimum(d, X[:, 2] - 0.25)
    return d


def evaluate_risk(trajs, post: Posterior, trunks_known, vmap, m, R, skip_first=True, sigma=0.08):
    """Model-based belief collision probability for each candidate (Eq. 16) and its
    conservative upper bound used for screening."""
    if skip_first and trajs.shape[1] > 2:
        trajs = trajs[:, 1:]
    K, Pn, _ = trajs.shape
    X = trajs.reshape(-1, 3)
    d_st = static_distance(X, post, trunks_known).reshape(K, Pn)
    hit_st = (d_st < R).any(1)
    clear = d_st.min(1)
    M = post.M
    trees = post.trees() if len(post.hyp_pts) else []
    cnt = np.zeros(K)
    dmin_st = d_st.min(1)
    psoft = np.zeros(K)
    if trees:
        for tr, rr in trees:
            if tr is None:
                cnt += hit_st
                psoft += norm_dist.cdf((P.r_A - dmin_st) / sigma)
                continue
            dd, ii = tr.query(X, distance_upper_bound=R + 0.5)
            ok = np.isfinite(dd)
            dh = np.full(len(X), np.inf)
            dh[ok] = dd[ok] - rr[ii[ok]]
            dh = dh.reshape(K, Pn)
            cnt += (dh < R).any(1) | hit_st
            psoft += norm_dist.cdf((P.r_A - np.minimum(dmin_st, dh.min(1))) / sigma)
    else:
        cnt = hit_st.astype(float) * M
        psoft = norm_dist.cdf((P.r_A - dmin_st) / sigma) * M
    p_mc = cnt / M
    p_soft = psoft / M
    n_u = np.zeros(K)
    if m["unknown"]:
        sub = trajs[:, : int(Pn * 0.75)]
        ijk, ok = vmap.index(sub.reshape(-1, 3))
        st = vmap.query(sub.reshape(-1, 3)).reshape(K, -1)
        lin = (ijk[:, 0] * 100000 + ijk[:, 1] * 300 + ijk[:, 2]).reshape(K, -1)
        for k in range(K):
            u = lin[k][st[k] == UNKNOWN]
            n_u[k] = len(np.unique(u))
    floor = 1 - (1 - P.p_U) ** n_u
    p_mean = 1 - (1 - p_soft) * (1 - floor)
    if m["bound"] and M >= 4:
        ub = np.where(cnt >= M, 1.0, beta_dist.ppf(1 - P.delta, cnt + 0.5, M - cnt + 0.5))
        ub = np.where(cnt == 0, beta_dist.ppf(1 - P.delta, 0.5, M + 0.5) * 0.5, ub)
    else:
        ub = p_mc
    U = 1 - (1 - ub) * (1 - floor)
    return U, p_mean, clear, n_u


def true_collision(path_true, gt_tree, gt_r, scene, r_A):
    if len(path_true) == 0:
        return False
    dd, ii = gt_tree.query(path_true, k=4)
    if np.any(dd - gt_r[ii] < r_A):
        return True
    T = scene.trunks
    if len(T):
        dx = path_true[:, None, 0] - T[None, :, 0]
        dy = path_true[:, None, 1] - T[None, :, 1]
        if np.any(np.sqrt(dx ** 2 + dy ** 2) - T[None, :, 2] < r_A):
            return True
    return bool(np.any(path_true[:, 2] < 0.15))


def est_to_true(X, p_true, p_est, th_true, th_est):
    """Map points from the estimated frame to the true frame (SE(2) + z)."""
    d = th_true - th_est
    c, s = math.cos(d), math.sin(d)
    Y = X.copy()
    v = X[..., :2] - p_est[:2]
    Y[..., 0] = p_true[0] + c * v[..., 0] - s * v[..., 1]
    Y[..., 1] = p_true[1] + s * v[..., 0] + c * v[..., 1]
    return Y


def true_to_est(X, p_true, p_est, th_true, th_est):
    return est_to_true(X, p_est, p_true, th_est, th_true)


def hb(q):
    q = np.clip(q, 1e-6, 1 - 1e-6)
    return -(q * np.log2(q) + (1 - q) * np.log2(1 - q))


# ---------------------------------------------------------------------------
# Counterfactual active perception (Eqs. 9-10)
# ---------------------------------------------------------------------------

def corridor_ambiguity(post: Posterior, corridor, R):
    """Per hypothesis group: q_g = P(group intersects corridor), H_g = H_b(q_g)."""
    if len(post.hyp_pts) == 0 or post.M < 2:
        return {}
    tr = cKDTree(corridor)
    dd, _ = tr.query(post.hyp_pts, distance_upper_bound=R + 0.3)
    near = np.isfinite(dd)
    res = {}
    if not near.any():
        return res
    gs = post.hyp_g[near]
    ms = post.hyp_m[near]
    for g in np.unique(gs):
        q = len(np.unique(ms[gs == g])) / post.M
        res[int(g)] = (q, float(hb(q)))
    return res


def predicted_visibility(pts, r, pose, yaw, sensor, trunks_known, occl):
    """Counterfactual observation model p_psi: probability each hypothesised point would be
    observed from a candidate viewpoint (FOV, known occluders, pixel-width detection)."""
    if len(pts) == 0:
        return np.zeros(0)
    m, depth, dist = in_fov(pts, pose, yaw, sensor)
    v = np.zeros(len(pts))
    idx = np.where(m)[0]
    if len(idx):
        tk = np.column_stack([trunks_known[:, :3], np.full(len(trunks_known), 9.0)]) if len(trunks_known) else np.zeros((0, 4))
        occ = segment_occluded(pose, pts[idx], tk, occl)
        wpx = sensor.focal * 2 * r[idx] / np.maximum(depth[idx], 0.2)
        pd = 1 / (1 + np.exp(-(wpx - sensor.w0) / sensor.w_soft))
        v[idx] = (~occ) * pd
    return v


def plan_active(p, yaw, post, best_traj, trunks_known, vmap, sensor, m, R, goal, W, L, rng):
    amb = corridor_ambiguity(post, best_traj, R)
    # unknown voxels along the corridor (also resolved by looking)
    st = vmap.query(best_traj)
    unk = best_traj[st == UNKNOWN]
    if not amb and len(unk) == 0:
        return None, [], amb
    occ_c = vmap.centers(OCC)
    if len(occ_c):
        near = np.linalg.norm(occ_c - p, axis=1) < 8.0
        occ_c = occ_c[near]
        if len(occ_c) > 260:
            occ_c = occ_c[rng.choice(len(occ_c), 260, replace=False)]
    occl = np.column_stack([occ_c, np.full(len(occ_c), 0.13)]) if len(occ_c) else np.zeros((0, 4))
    gdir = math.atan2(goal[1] - p[1], goal[0] - p[0])
    lat = np.array([-math.sin(gdir), math.cos(gdir), 0.0])
    acts = []
    for dy in (-35, 35, -70, 70):
        acts.append((f"yaw {dy:+d} deg", p.copy(), wrap(yaw + math.radians(dy)), 0.0))
    for s in (-1, 1):
        q = p + lat * 0.65 * s
        q[1] = np.clip(q[1], -W / 2 + 0.4, W / 2 - 0.4)
        acts.append((f"side-step {'L' if s > 0 else 'R'}", q, wrap(gdir - s * math.radians(25)), 0.65))
    q = p + np.array([0, 0, 0.5])
    q[2] = min(q[2], 3.6)
    acts.append(("rise +0.5 m", q, gdir, 0.5))
    # sample hypothesis points per group (subsampled)
    gpts = {}
    for g in amb:
        sel = np.where(post.hyp_g == g)[0]
        if len(sel) > 120:
            sel = sel[rng.choice(len(sel), 120, replace=False)]
        gpts[g] = sel
    scored = []
    for name, q, yq, dist in acts:
        path = np.linspace(p, q, 5)[None] if dist > 0 else np.repeat(p[None, None], 2, axis=1)
        U, _, clear, _ = evaluate_risk(path, post, trunks_known, vmap, m, R)
        ig = 0.0
        for g, (qg, Hg) in amb.items():
            sel = gpts[g]
            v = predicted_visibility(post.hyp_pts[sel], post.hyp_r[sel], q, yq, sensor, trunks_known, occl)
            ig += Hg * float(v.mean()) if len(v) else 0.0
        if len(unk):
            vu = predicted_visibility(unk, np.full(len(unk), 0.05), q, yq, sensor, trunks_known, occl)
            ig += 0.25 * min(1.0, vu.sum() / 6.0)
        energy = abs(wrap(yq - yaw)) / math.pi
        Q = ig - 0.12 * dist - 0.05 * energy - 2.0 * float(U[0])
        scored.append({"name": name, "pos": q.tolist(), "yaw": float(yq), "IG": ig, "dist": dist,
                       "energy": energy, "risk": float(U[0]), "Q": Q, "feasible": bool(U[0] <= P.eps)})
    feas = [s for s in scored if s["feasible"]]
    best = max(feas, key=lambda s: s["Q"]) if feas else None
    return best, scored, amb


# ---------------------------------------------------------------------------
# Closed-loop episode (Algorithm 1)
# ---------------------------------------------------------------------------

def run_episode(scene_cfg: SceneConfig, mcfg: dict, ens, seed=0, stress=None, record=False,
                max_steps=None, frame_every=1):
    stress = stress or {}
    rng = np.random.default_rng(seed)
    scene = generate_scene(scene_cfg)
    sensor = make_sensor(mcfg, stress)
    vmap = VoxelMap(scene.cfg)
    mem = DetectionMemory(len(scene.pts), mcfg["window"])
    builder = PosteriorBuilder(ens, M=mcfg["M"], connectivity=mcfg["connectivity"],
                               diversity=mcfg["diversity"])
    L, W = scene.cfg.length, scene.cfg.width
    goal = scene.goal.copy()
    p_true = scene.start.copy()
    yaw_t = 0.0
    p_est = p_true.copy()
    yaw_e = 0.0
    cov = np.diag([0.0025, 0.0025, 0.0002])
    odo_kind = {"trunk": "vins", "vins": "vins", "vio": "vio", "lio": "lio"}[mcfg["loc"]]
    odo = Odometry(odo_kind, np.random.default_rng(seed * 17 + 5), perturb=0.04)
    est = TrunkAnchoredEstimator(np.array([p_true[0], p_true[1], 0.0])) if mcfg["loc"] == "trunk" else None
    dr_pose = np.array([p_true[0], p_true[1], 0.0])
    trunks_known = {}
    vel = np.zeros(3)
    prev_pose = np.array([p_true[0], p_true[1], 0.0])

    out = {"success": False, "collision": False, "timeout": False, "steps": 0, "dist": 0.0, "view_move": 0.0,
           "stops": 0, "maneuvers": 0, "crit_total": 0, "crit_missed": 0, "voi": [], "calib": [],
           "lat": [], "stage": {k: [] for k in ("localize", "perceive", "posterior", "plan", "active", "supervise")}}
    frames = []
    stuck = 0
    scan_dir = 1
    pending_voi = None
    since_man = 99
    max_steps = max_steps or P.max_steps
    for step in range(max_steps):
        t = step * P.dt
        t0 = time.perf_counter()
        # ---------------- localization ---------------------------------------
        pose_true = np.array([p_true[0], p_true[1], yaw_t])
        if step > 0:
            om, osg = odo.measure(prev_pose, pose_true)
            if est is not None:
                meas = trunk_measurements(scene, pose_true, p_true[2], rng)
                e3, cov, _ = est.step(om, osg, [(r, b) for r, b, _ in meas])
            else:
                from .localization import compose
                dr_pose = compose(dr_pose, om)
                e3 = dr_pose
                cov = cov + np.diag(osg ** 2)
            p_est = np.array([e3[0], e3[1], p_true[2]])
            yaw_e = e3[2]
        prev_pose = pose_true
        t1 = time.perf_counter()
        # ---------------- perception -----------------------------------------
        det, obs, _ = detect(scene, p_true, yaw_t, sensor, rng, t=t, vel=vel)
        obs_e = true_to_est(obs, p_true, p_est, yaw_t, yaw_e)
        mem.update(det, obs_e, step)
        carve(vmap, scene, p_true, p_est, yaw_t if sensor.kind != "lidar" else 0.0, sensor, rng,
              nh=52 if sensor.kind != "lidar" else 72, nv=34)
        tv = trunk_visible(scene, p_true, yaw_t, sensor)
        for j in np.where(tv)[0]:
            if np.linalg.norm(scene.trunks[j, :2] - p_true[:2]) < sensor.range_max:
                c = true_to_est(np.array([[scene.trunks[j, 0], scene.trunks[j, 1], 0.0]]), p_true, p_est, yaw_t, yaw_e)[0]
                trunks_known[j] = [c[0], c[1], scene.trunks[j, 2]]
        tk = np.array(list(trunks_known.values())).reshape(-1, 3)
        act = mem.active(step)
        if len(act):
            near = np.linalg.norm(mem.pos[act] - p_est, axis=1) < P.local_radius
            act = act[near]
        frags = extract_fragments(scene, act, mem.pos)
        t2 = time.perf_counter()
        # ---------------- posterior ------------------------------------------
        tk4 = np.column_stack([tk, np.full(len(tk), 9.0)]) if len(tk) else np.zeros((0, 4))
        post = builder.build(scene, frags, vmap, tk4, rng, complete=(mcfg["completion"] == "mdn"), cam=p_est,
                             w0=sensor.w0 if sensor.kind != "lidar" else 1.0)
        t3 = time.perf_counter()
        # ---------------- candidates + chance constraint ---------------------
        speed = np.linalg.norm(vel)
        rinf = inflation_radius(cov, max(speed, 0.5), r0=0.03, beta=0.1) if mcfg["inflate"] else 0.03
        R = P.r_A + rinf
        heading = vel if speed > 0.1 else np.array([math.cos(yaw_e), math.sin(yaw_e), 0.0])
        trajs, meta = candidates(p_est, heading, goal, W, L)
        sig_b = math.sqrt(max(np.linalg.eigvalsh(cov[:2, :2]).max(), 0) + 0.045 ** 2)
        U, p_mean, clear, n_u = evaluate_risk(trajs, post, tk, vmap, mcfg, R, sigma=sig_b)
        ends = trajs[:, -1]
        J = (np.linalg.norm(ends - goal, axis=1) / P.lookahead
             + 0.25 * np.array([1 / mt[2] for mt in meta]) * 0.4
             + 0.04 * np.abs([mt[0] for mt in meta]) + 0.05 * np.abs([mt[1] for mt in meta])
             + 0.6 * U)
        safe = U <= P.eps
        t4 = time.perf_counter()
        # ---------------- ground-truth geometry at this time -----------------
        gt_pts = scene.points_at(t)
        gt_tree = cKDTree(gt_pts)
        # critical false negatives along the prospective corridor
        k_best_any = int(np.argmin(J))
        corr_e = trajs[k_best_any]
        corr_t = est_to_true(corr_e, p_true, p_est, yaw_t, yaw_e)
        near_idx = gt_tree.query_ball_point(corr_t, P.r_A + 0.05)
        near_idx = np.unique(np.concatenate([np.array(x, int) for x in near_idx])) if len(near_idx) else np.zeros(0, int)
        if len(near_idx):
            edges = np.unique(scene.pt_edge[near_idx])
            q_e = true_to_est(gt_pts[near_idx], p_true, p_est, yaw_t, yaw_e)
            po = post.p_occ(q_e, tol=0.09)
            if mcfg["unknown"]:
                po = np.maximum(po, (vmap.query(q_e) == UNKNOWN).astype(float))
            for e in edges:
                sel = scene.pt_edge[near_idx] == e
                out["crit_total"] += 1
                if not np.any(po[sel] >= P.tau):
                    out["crit_missed"] += 1
        # calibration record: predicted belief vs realised collision of candidates
        if step % 2 == 0:
            ks = rng.choice(len(trajs), min(10, len(trajs)), replace=False)
            for k in ks:
                tt = est_to_true(trajs[k], p_true, p_est, yaw_t, yaw_e)
                out["calib"].append((float(p_mean[k]), int(true_collision(tt, gt_tree, scene.pt_r, scene, P.r_A))))
        # ---------------- VOI bookkeeping (after a sensing maneuver) ---------
        def oracle_J(traj_e):
            if traj_e is None:
                return np.linalg.norm(p_true - goal) / P.lookahead + 0.0
            tt = est_to_true(traj_e, p_true, p_est, yaw_t, yaw_e)
            return np.linalg.norm(tt[-1] - goal) / P.lookahead + 2.0 * true_collision(tt, gt_tree, scene.pt_r, scene, P.r_A)

        if pending_voi is not None:
            k_after = int(np.argmin(np.where(safe, J, np.inf))) if safe.any() else None
            j_after = oracle_J(trajs[k_after] if k_after is not None else None)
            out["voi"].append(pending_voi["J_before"] - j_after - pending_voi["cost"])
            pending_voi = None
        # ---------------- active perception ----------------------------------
        mode = "goal"
        maneuver = None
        scored = []
        t5 = time.perf_counter()
        if mcfg["active"]:
            best_safe_U = U[safe].min() if safe.any() else 1.0
            if (not safe.any()) or (best_safe_U > P.eps * 0.5 and since_man >= 2):
                maneuver, scored, amb = plan_active(p_est, yaw_e, post, corr_e, tk, vmap, sensor, mcfg, R, goal,
                                                    W, L, rng)
                if maneuver is not None and maneuver["Q"] < 0.08:
                    maneuver = None
        t6 = time.perf_counter()
        # ---------------- selection + supervisor -----------------------------
        chosen = None
        if maneuver is not None:
            mode = "sense"
        elif safe.any():
            order = np.argsort(np.where(safe, J, np.inf))
            for k in order[: int(safe.sum())]:
                if not mcfg["supervisor"]:
                    chosen = int(k)
                    break
                # verified clearance on the first interval + stopping distance; unknown is blocking
                v_cmd = P.v_max * meta[k][2]
                d_stop = v_cmd ** 2 / (2 * P.a_brake) + v_cmd * P.t_react
                nxt, _ = arc_point(trajs[k], v_cmd * P.dt + d_stop)
                seg = np.linspace(p_est, nxt, 6)
                dver = static_distance(seg, post, tk)
                h = dver.min() - (P.r_A + 0.04)
                blocked = mcfg["unknown"] and np.any(vmap.query(seg[2:]) == UNKNOWN)
                if h >= 0 and not blocked:
                    chosen = int(k)
                    break
            if chosen is None:
                mode = "brake"
        else:
            mode = "hover"
        if mode in ("hover", "brake"):
            # retreat logic: slow move that strictly increases verified clearance
            cur = static_distance(p_est[None], post, tk)[0]
            if cur < R + 0.1:
                firsts = np.array([arc_point(tr_, 0.35)[0] for tr_ in trajs])
                dn = static_distance(firsts, post, tk)
                kk = int(np.argmax(dn))
                if dn[kk] > cur + 0.05:
                    chosen, mode = kk, "retreat"
        t7 = time.perf_counter()
        # ---------------- execute first control interval ---------------------
        since_man = 0 if mode == "sense" else since_man + 1
        if mode == "sense":
            if pending_voi is None:
                kb = int(np.argmin(np.where(safe, J, np.inf))) if safe.any() else None
                pending_voi = {"J_before": oracle_J(trajs[kb] if kb is not None else None),
                               "cost": 0.02 + 0.08 * maneuver["dist"]}
            q_e = np.array(maneuver["pos"])
            d_e = q_e - p_est
            target_yaw = maneuver["yaw"]
            out["maneuvers"] += 1
            out["view_move"] += float(np.linalg.norm(d_e)) + 0.15 * abs(wrap(target_yaw - yaw_e))
        elif mode in ("goal", "retreat"):
            v_cmd = P.v_max * meta[chosen][2] if mode == "goal" else 0.7
            nxt, _ = arc_point(trajs[chosen], v_cmd * P.dt)
            d_e = nxt - p_est
            target_yaw = math.atan2(d_e[1], d_e[0]) if np.linalg.norm(d_e[:2]) > 0.05 else yaw_e
            stuck = 0 if mode == "goal" else stuck + 1
            if mode == "retreat":
                out["stops"] += 1
        else:
            d_e = np.zeros(3)
            scan_dir = -scan_dir if step % 4 == 0 else scan_dir
            target_yaw = wrap(yaw_e + scan_dir * math.radians(40))
            out["stops"] += 1
            stuck += 1
        # body-frame command -> true motion
        dth = yaw_t - yaw_e
        c, s_ = math.cos(dth), math.sin(dth)
        d_t = np.array([c * d_e[0] - s_ * d_e[1], s_ * d_e[0] + c * d_e[1], d_e[2]])
        d_t += rng.normal(0, 0.015, 3) * (np.linalg.norm(d_e) > 0)
        seg_true = np.linspace(p_true, p_true + d_t, 6)
        collided = true_collision(seg_true[1:], gt_tree, scene.pt_r, scene, P.r_A) if np.linalg.norm(d_t) > 1e-6 else False
        p_true = p_true + d_t
        vel = d_t / P.dt
        yaw_t = wrap(yaw_t + wrap(target_yaw - yaw_e))
        out["dist"] += float(np.linalg.norm(d_t))
        t8 = time.perf_counter()
        st = out["stage"]
        st["localize"].append(t1 - t0)
        st["perceive"].append(t2 - t1)
        st["posterior"].append(t3 - t2)
        st["plan"].append((t4 - t3) + (t8 - t7))
        st["active"].append(t6 - t5)
        st["supervise"].append(t7 - t6)
        out["lat"].append(t8 - t0)
        if record and step % frame_every == 0:
            ks = np.argsort(J)[:10]
            fr = {
                "step": step, "t": t, "mode": mode, "p_true": p_true.tolist(), "p_est": p_est.tolist(),
                "yaw": float(yaw_t), "R": float(R), "r_inflate": float(rinf),
                "sigma_xy": float(math.sqrt(max(np.linalg.eigvalsh(cov[:2, :2]).max(), 0))),
                "U_best": float(U[safe].min()) if safe.any() else float(U.min()),
                "n_safe": int(safe.sum()), "clearance": float(clear[chosen]) if chosen is not None else float(clear.max()),
                "cands": [{"pts": np.round(est_to_true(trajs[k], p_true - d_t, p_est, yaw_t, yaw_e), 3).tolist(),
                           "U": float(U[k]), "safe": bool(safe[k])} for k in ks],
                "chosen": (np.round(est_to_true(trajs[chosen], p_true - d_t, p_est, yaw_t, yaw_e), 3).tolist()
                           if chosen is not None else None),
                "n_groups": len(post.groups), "n_obs": int(len(post.obs_pts)),
                "maneuver": maneuver, "scored": scored, "collided": bool(collided),
                "entropy": float(sum(hb(np.array([g.get("q", 0.5)])) [0] for g in post.groups if g.get("kind") == "bridge")),
            }
            if len(post.hyp_pts):
                sel = rng.choice(len(post.hyp_pts), min(700, len(post.hyp_pts)), replace=False)
                fr["hyp"] = np.round(est_to_true(post.hyp_pts[sel], p_true - d_t, p_est, yaw_t, yaw_e), 3).tolist()
                fr["hyp_m"] = post.hyp_m[sel].tolist()
            if len(post.obs_pts):
                sel = rng.choice(len(post.obs_pts), min(900, len(post.obs_pts)), replace=False)
                fr["obs"] = np.round(est_to_true(post.obs_pts[sel], p_true - d_t, p_est, yaw_t, yaw_e), 3).tolist()
            frames.append(fr)
        out["steps"] = step + 1
        if collided:
            out["collision"] = True
            dd, ii = gt_tree.query(seg_true[1:], k=4)
            j = int(ii.ravel()[np.argmin((dd - scene.pt_r[ii]).ravel())])
            dtk = np.linalg.norm(scene.trunks[:, :2] - p_true[:2], axis=1) - scene.trunks[:, 2] if len(scene.trunks) else np.array([9.0])
            out["collision_info"] = {"pt": j, "r_mm": float(scene.pt_r[j] * 1000), "level": int(scene.edges[scene.pt_edge[j]].level),
                                     "ever_detected": bool(mem.count[j] > 0), "last_seen": int(mem.last[j]), "step": step,
                                     "edge_detected_frac": float(np.mean(mem.count[scene.pt_edge == scene.pt_edge[j]] > 0)),
                                     "trunk_clear": float(dtk.min()), "mode": mode,
                                     "pred_clear": float(static_distance(true_to_est(seg_true[1:], p_true - d_t, p_est, yaw_t, yaw_e), post, tk).min())}
            break
        if np.linalg.norm(p_est - goal) < 0.6:
            # mission declared complete on the onboard estimate; success also requires the
            # true vehicle to be within a localisation-tolerant radius of the goal
            out["goal_error"] = float(np.linalg.norm(p_true - goal))
            out["success"] = out["goal_error"] < 1.5
            out["timeout"] = not out["success"]
            break
        if stuck >= P.stuck_limit:
            out["timeout"] = True
            break
    else:
        out["timeout"] = True
    out["time_s"] = out["steps"] * P.dt
    out["p95_ms"] = float(np.percentile(out["lat"], 95) * 1000) if out["lat"] else 0.0
    if record:
        out["frames"] = frames
        out["scene"] = scene_payload(scene)
    return out


def scene_payload(scene, max_pts=12000):
    n = len(scene.pts)
    idx = np.arange(n) if n <= max_pts else np.linspace(0, n - 1, max_pts).astype(int)
    return {
        "cfg": scene.cfg.to_dict(),
        "trunks": np.round(scene.trunks, 3).tolist(),
        "pts": np.round(scene.pts[idx], 3).tolist(),
        "r": np.round(scene.pt_r[idx], 4).tolist(),
        "edge": scene.pt_edge[idx].tolist(),
        "foliage": np.round(scene.foliage, 3).tolist(),
        "start": scene.start.tolist(), "goal": scene.goal.tolist(),
        "summary": scene.summary(),
    }
