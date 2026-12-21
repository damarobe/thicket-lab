"""Stage (4): structural landmark (trunk-anchored) sliding-window localization.

Robust objective of Eq. (13) in SE(2)+z: odometry (IMU/VIO) factors, trunk
range-bearing factors with a robust penalty rho, Mahalanobis gating and an
ambiguity ratio test that rejects aliased trunk matches. The marginal
covariance P_t feeds the clearance inflation of Eq. (14).
"""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm

from .forest import trunk_visible, SensorModel

# odometry noise profiles: (sigma_rel_trans, sigma_abs_trans, sigma_yaw, bias random walk)
ODOMETRY = {
    "vio": (0.04, 0.008, 0.0035, 0.0009),    # reactive VIO (seVAE-ORACLE style)
    "vins": (0.025, 0.005, 0.0022, 0.00045), # tuned VINS (2026-style baseline)
    "lio": (0.010, 0.002, 0.0009, 0.0001),   # FAST-LIO2 style LiDAR-inertial
}


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def compose(p, d):
    c, s = math.cos(p[2]), math.sin(p[2])
    return np.array([p[0] + c * d[0] - s * d[1], p[1] + s * d[0] + c * d[1], wrap(p[2] + d[2])])


def between(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap(b[2] - a[2])])


class Odometry:
    """Relative-motion measurements with noise and slowly varying bias."""

    def __init__(self, kind="vins", rng=None, perturb=0.0):
        self.kind = kind
        self.sr, self.sa, self.sy, self.brw = ODOMETRY[kind]
        self.rng = rng or np.random.default_rng(0)
        self.bias = np.zeros(3)
        self.perturb = perturb

    def measure(self, p_prev, p_now):
        d = between(p_prev, p_now)
        dist = math.hypot(d[0], d[1])
        self.bias += self.rng.normal(0, self.brw, 3) * np.array([1, 1, 0.6])
        st = self.sr * dist + self.sa
        scale = 1.0
        if self.perturb > 0 and self.rng.random() < self.perturb:
            scale = 4.0      # IMU / camera perturbation spike
        n = self.rng.normal(0, 1, 3) * np.array([st, st, self.sy]) * scale
        meas = d + n + self.bias * np.array([dist, dist, 1.0])
        sig = np.array([st, st, self.sy]) * 1.2 + np.abs(self.bias) * 0.5 + 1e-4
        return meas, sig


class TrunkAnchoredEstimator:
    def __init__(self, init_pose, W=6, robust=True, sigma_r=0.05, sigma_b=0.012,
                 gate=9.21, ratio=1.5, init_cov=None):
        self.W = W
        self.robust = robust
        self.sr, self.sb = sigma_r, sigma_b
        self.gate, self.ratio = gate, ratio
        self.window = [np.array(init_pose, float)]
        self.odo = []                        # between window poses
        self.obs = [[]]                      # per window pose: list of (lm, r, b)
        self.prior_mu = np.array(init_pose, float)
        P0 = init_cov if init_cov is not None else np.diag([0.01, 0.01, 0.0004])
        self.prior_L = np.linalg.cholesky(np.linalg.inv(P0)).T
        self.lm = {}                         # id -> [pos(2), nobs]
        self.next_lm = 0
        self.cov = P0.copy()
        self.bias = np.zeros(3)              # estimated odometry bias (shared in window)
        self.bias_sig = np.array([0.02, 0.02, 0.004])
        self.drift_cov = np.zeros((3, 3))    # consistency floor for unmodelled drift
        self.stats = {"assoc": 0, "rejected": 0, "new": 0}

    # -------------------------------------------------------------------
    def _associate(self, pose, meas):
        pairs, rej, new = [], 0, 0
        c, s = math.cos(pose[2]), math.sin(pose[2])
        ids = list(self.lm.keys())
        L = np.array([self.lm[i][0] for i in ids]).reshape(-1, 2)
        Pxy = self.cov[:2, :2]
        for (r, b) in meas:
            w = pose[:2] + r * np.array([math.cos(pose[2] + b), math.sin(pose[2] + b)])
            sig2 = self.sr ** 2 + (r * self.sb) ** 2 + r * r * self.cov[2, 2] + np.trace(Pxy) / 2 + 0.01
            if len(L):
                d2 = np.sum((L - w) ** 2, 1) / sig2
                o = np.argsort(d2)
                j1 = o[0]
                if d2[j1] < self.gate:
                    if self.robust and len(o) > 1 and d2[o[1]] < self.gate and \
                            math.sqrt(d2[o[1]]) < self.ratio * math.sqrt(d2[j1]):
                        rej += 1          # ambiguous match rejected
                        continue
                    pairs.append((ids[j1], r, b))
                    continue
                if d2[j1] < 4 * self.gate:
                    rej += 1 if self.robust else 0
                    if self.robust:
                        continue
                    pairs.append((ids[j1], r, b))
                    continue
            lid = self.next_lm
            self.next_lm += 1
            self.lm[lid] = [w.copy(), 0]
            pairs.append((lid, r, b))
            new += 1
        return pairs, rej, new

    def _debias(self, m):
        dist = math.hypot(m[0], m[1])
        return m - self.bias * np.array([dist, dist, 1.0])

    def step(self, odo_meas, odo_sig, meas):
        pred = compose(self.window[-1], self._debias(odo_meas))
        # propagate covariance for gating
        J = np.eye(3)
        c, s = math.cos(self.window[-1][2]), math.sin(self.window[-1][2])
        J[0, 2] = -s * odo_meas[0] - c * odo_meas[1]
        J[1, 2] = c * odo_meas[0] - s * odo_meas[1]
        Q = np.diag(odo_sig ** 2)
        self.cov = J @ self.cov @ J.T + Q
        pairs, rej, new = self._associate(pred, meas)
        self.window.append(pred)
        self.odo.append((odo_meas, odo_sig))
        self.obs.append(pairs)
        self.stats["assoc"] += len(pairs) - new
        self.stats["rejected"] += rej
        self.stats["new"] += new
        n_old = len(pairs) - new
        if len(pairs):
            self._optimize()
        self.drift_cov += np.diag(odo_sig ** 2) * (0.15 if n_old >= 2 else 0.6)
        self.drift_cov *= 0.97 if n_old >= 2 else 1.0
        if len(self.window) > self.W:
            self._slide()
        return self.window[-1].copy(), self.cov + self.drift_cov, {"assoc": n_old, "rejected": rej, "new": new}

    def _optimize(self):
        n = len(self.window)
        lids = sorted({p[0] for ob in self.obs for p in ob})
        lidx = {l: i for i, l in enumerate(lids)}
        x0 = np.concatenate([np.concatenate(self.window), np.concatenate([self.lm[l][0] for l in lids]),
                             self.bias])
        nl = len(lids)
        lm_prior = np.array([self.lm[l][0] for l in lids])
        lm_sig = np.array([0.6 / math.sqrt(self.lm[l][1] + 1) + 0.03 for l in lids])

        def res(x):
            P = x[:3 * n].reshape(n, 3)
            Lm = x[3 * n:3 * n + 2 * nl].reshape(-1, 2)
            bb_ = x[3 * n + 2 * nl:]
            out = []
            d0 = P[0] - self.prior_mu
            d0[2] = wrap(d0[2])
            out.append(self.prior_L @ d0)
            for i, (m, sg) in enumerate(self.odo):
                dist = math.hypot(m[0], m[1])
                d = between(P[i], P[i + 1]) - (m - bb_ * np.array([dist, dist, 1.0]))
                d[2] = wrap(d[2])
                out.append(d / sg)
            for i, ob in enumerate(self.obs):
                for (l, r, b) in ob:
                    q = Lm[lidx[l]]
                    dx, dy = q[0] - P[i, 0], q[1] - P[i, 1]
                    rr = math.hypot(dx, dy)
                    bb = wrap(math.atan2(dy, dx) - P[i, 2])
                    out.append(np.array([(rr - r) / self.sr, wrap(bb - b) / self.sb]))
            out.append(((Lm - lm_prior) / lm_sig[:, None]).ravel())
            out.append((bb_ - self.bias) / self.bias_sig)
            return np.concatenate(out)

        sol = least_squares(res, x0, loss="huber" if self.robust else "linear", f_scale=2.0,
                            method="trf", max_nfev=12, x_scale="jac")
        x = sol.x
        P = x[:3 * n].reshape(n, 3)
        P[:, 2] = wrap(P[:, 2])
        self.window = [p.copy() for p in P]
        Lm = x[3 * n:3 * n + 2 * nl].reshape(-1, 2)
        self.bias = x[3 * n + 2 * nl:].copy()
        for l, q in zip(lids, Lm):
            self.lm[l][0] = q.copy()
        for ob in self.obs[-1:]:
            for (l, _, _) in ob:
                self.lm[l][1] += 1
        try:
            Jm = sol.jac
            H = Jm.T @ Jm + 1e-9 * np.eye(Jm.shape[1])
            C = np.linalg.inv(H)
            k = 3 * (n - 1)
            self.cov = C[k:k + 3, k:k + 3]
            self._full_cov = C
        except np.linalg.LinAlgError:
            pass

    def _slide(self):
        # marginalise the oldest pose by moving the prior to the next one
        C = getattr(self, "_full_cov", None)
        if C is not None and C.shape[0] >= 6:
            P1 = C[3:6, 3:6] + np.eye(3) * 1e-6
        else:
            P1 = self.cov + np.eye(3) * 1e-4
        self.window.pop(0)
        self.odo.pop(0)
        self.obs.pop(0)
        self.prior_mu = self.window[0].copy()
        try:
            self.prior_L = np.linalg.cholesky(np.linalg.inv(P1)).T
        except np.linalg.LinAlgError:
            self.prior_L = np.diag(1 / np.sqrt(np.maximum(np.diag(P1), 1e-6)))
        self._full_cov = None


def trunk_measurements(scene, pose_true, z, rng, sensor=None, rmax=7.0, sr=0.05, sb=0.012):
    sensor = sensor or SensorModel()
    cam = np.array([pose_true[0], pose_true[1], z])
    vis = trunk_visible(scene, cam, pose_true[2], sensor)
    out = []
    for j in np.where(vis)[0]:
        dx, dy = scene.trunks[j, 0] - cam[0], scene.trunks[j, 1] - cam[1]
        r = math.hypot(dx, dy)
        if r > rmax or r < 0.4:
            continue
        b = wrap(math.atan2(dy, dx) - pose_true[2])
        out.append((r + rng.normal(0, sr), b + rng.normal(0, sb), int(j)))
    return out


def inflation_radius(cov, v, r0=0.05, beta=0.05, t_react=0.12):
    """Eq. (14): r_inflate = r0 + z_{1-beta} sqrt(n^T P n) + v dt_react (worst-case normal)."""
    ev = np.linalg.eigvalsh(cov[:2, :2])
    return float(r0 + norm.ppf(1 - beta) * math.sqrt(max(ev.max(), 0)) + v * t_react)


# ---------------------------------------------------------------------------
# E3 localization experiment
# ---------------------------------------------------------------------------

def localization_run(scene, seed=0, steps=110, speed=1.2, dt=0.5, perturb=0.06, blackout=(46, 58),
                     odo_kind="vins"):
    rng = np.random.default_rng(seed)
    L = scene.cfg.length
    # weaving reference trajectory through the stand
    xs = np.linspace(0.6, L - 0.6, steps)
    amp = min(2.6, scene.cfg.width / 2 - 1.2)
    ys = amp * np.sin(2 * np.pi * xs / 11.0 + seed * 0.7)
    yaw = np.arctan2(np.gradient(ys), np.gradient(xs))
    true = np.column_stack([xs, ys, yaw])
    z = 2.0
    methods = {
        "dead_reckoning": dict(odo=odo_kind, trunks=False, robust=False),
        "trunk_naive": dict(odo=odo_kind, trunks=True, robust=False),
        "thicket": dict(odo=odo_kind, trunks=True, robust=True),
        "lio": dict(odo="lio", trunks=False, robust=False),
    }
    out = {"true": true.tolist(), "trunks": scene.trunks[:, :3].tolist(), "methods": {}}
    meas_rng_seed = seed * 7 + 3
    for name, cfg in methods.items():
        orng = np.random.default_rng(seed * 13 + 1)   # identical odometry noise stream
        mrng = np.random.default_rng(meas_rng_seed)
        odo = Odometry(cfg["odo"], orng, perturb=perturb if cfg["odo"] != "lio" else perturb * 0.3)
        est = true[0].copy()
        cov = np.diag([0.01, 0.01, 0.0004])
        filt = TrunkAnchoredEstimator(true[0], robust=cfg["robust"]) if cfg["trunks"] else None
        E, C, A, R = [est.copy()], [cov.copy()], [0], [0]
        for k in range(1, steps):
            m, sg = odo.measure(true[k - 1], true[k])
            ms = trunk_measurements(scene, true[k], z, mrng)
            if blackout and blackout[0] <= k < blackout[1]:
                ms = []
            if filt is not None:
                est, cov, info = filt.step(m, sg, [(r, b) for r, b, _ in ms])
                A.append(info["assoc"])
                R.append(info["rejected"])
            else:
                est = compose(est, m)
                Jc = np.eye(3)
                cov = cov + np.diag(sg ** 2) * 1.0
                A.append(0)
                R.append(0)
            E.append(est.copy())
            C.append(cov.copy())
        E = np.array(E)
        err = E[:, :2] - true[:, :2]
        en = np.linalg.norm(err, axis=1)
        yerr = np.abs(wrap(E[:, 2] - true[:, 2]))
        nees = np.array([e @ np.linalg.solve(c[:2, :2] + 1e-9 * np.eye(2), e) for e, c in zip(err, C)])
        jumps = int(np.sum(np.abs(np.diff(en)) > 0.35))
        rpe = []
        for k in range(5, steps):
            dt_true = between(true[k - 5], true[k])
            dt_est = between(E[k - 5], E[k])
            rpe.append(math.hypot(*(dt_true[:2] - dt_est[:2])))
        reloc = None
        if blackout:
            reloc = float(en[min(blackout[1], steps - 1)] - en[blackout[0]])
        sig = np.sqrt([max(np.linalg.eigvalsh(c[:2, :2]).max(), 0) for c in C])
        rinf = [inflation_radius(c, speed) for c in C]
        out["methods"][name] = {
            "est": E.tolist(), "err": en.tolist(), "yaw_err_deg": np.degrees(yerr).tolist(),
            "sigma": sig.tolist(), "r_inflate": rinf, "nees": nees.tolist(),
            "assoc": A, "rejected": R,
            "metrics": {
                "ATE_rmse_m": float(np.sqrt(np.mean(en ** 2))),
                "final_err_m": float(en[-1]),
                "RPE5_m": float(np.mean(rpe)),
                "yaw_rmse_deg": float(np.degrees(np.sqrt(np.mean(yerr ** 2)))),
                "jumps": jumps,
                "nees_violation_frac": float(np.mean(nees > 9.21)),
                "blackout_drift_m": reloc,
                "rejected_assoc": int(np.sum(R)),
                "mean_r_inflate_m": float(np.mean(rinf)),
            },
        }
    out["blackout"] = list(blackout) if blackout else None
    out["dt"] = dt
    return out
