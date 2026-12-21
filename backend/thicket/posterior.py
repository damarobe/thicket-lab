"""Stage (3): stochastic topology-constrained branch-graph posterior.

* fragment extraction from accumulated detections
* autoregressive-style completion decoder = mixture density network (MDN)
  ensemble in PyTorch, trained by hiding known branch segments (Sec. II)
* mixture posterior q_theta(G|o) = sum_k alpha_k q_k (Eq. 8)
* connectivity / trunk-attachment / taper priors
* Monte-Carlo occupancy (Eq. 11), epistemic/aleatoric split and
  unknown-space floor (Eq. 12)
"""
from __future__ import annotations

import os
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree

from .forest import SceneConfig, generate_scene, UNKNOWN, FREE

torch.set_num_threads(max(1, os.cpu_count() or 1))

D_IN, D_OUT = 10, 3
STEP = 0.04

# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def local_frame(t):
    t = t / (np.linalg.norm(t) + 1e-9)
    z = np.array([0.0, 0.0, 1.0])
    n1 = np.cross(z, t)
    if np.linalg.norm(n1) < 1e-4:
        n1 = np.array([1.0, 0.0, 0.0])
    n1 /= np.linalg.norm(n1)
    n2 = np.cross(t, n1)
    return t, n1, n2


def chord_to_target(e, t, q):
    """Hidden-continuation parametrisation y = (log l, theta1, theta2)."""
    c = q - e
    l = np.linalg.norm(c)
    u = c / (l + 1e-9)
    t, n1, n2 = local_frame(t)
    a, b, g = u @ t, u @ n1, u @ n2
    th1 = math.atan2(b, a)
    th2 = math.atan2(g, math.sqrt(a * a + b * b))
    return np.array([math.log(max(l, 1e-3)), th1, th2])


def target_to_curve(e, t, y, r_end, is_base, step=STEP):
    l = float(np.clip(math.exp(y[0]), 0.06, 3.2))
    th1 = float(np.clip(y[1], -1.45, 1.45))
    th2 = float(np.clip(y[2], -1.45, 1.45))
    t, n1, n2 = local_frame(t)
    u = math.cos(th2) * (math.cos(th1) * t + math.sin(th1) * n1) + math.sin(th2) * n2
    q = e + u * l
    return bezier(e, t, q, r_end, is_base, step)


def bezier(e, t, q, r_end, is_base, step=STEP):
    l = np.linalg.norm(q - e)
    c = e + t / (np.linalg.norm(t) + 1e-9) * l * 0.45
    n = max(2, int(math.ceil(l * 1.08 / step)) + 1)
    s = np.linspace(0, 1, n)[1:, None]
    pts = (1 - s) ** 2 * e + 2 * (1 - s) * s * c + s ** 2 * q
    sv = s[:, 0]
    r = r_end * (1 + 0.5 * sv) if is_base else r_end * (1 - 0.35 * sv)
    return pts, np.maximum(r, 0.002)


# ---------------------------------------------------------------------------
# Endpoint features (shared by training and inference)
# ---------------------------------------------------------------------------

def endpoint_features(seg, r_end, is_base, trunks, H=5.0):
    """seg: ordered points of the visible fragment, last point is the endpoint."""
    n = len(seg)
    k = min(6, n - 1)
    t = seg[-1] - seg[-1 - k]
    flen = float(np.sum(np.linalg.norm(np.diff(seg, axis=0), axis=1)))
    t = t / (np.linalg.norm(t) + 1e-9)
    if n >= 6:
        h = n // 2
        t1 = seg[h] - seg[0]
        t2 = seg[-1] - seg[h]
        bend = math.acos(np.clip(t1 @ t2 / (np.linalg.norm(t1) * np.linalg.norm(t2) + 1e-9), -1, 1))
    else:
        bend = 0.0
    e = seg[-1]
    if len(trunks):
        d = trunks[:, :2] - e[:2]
        dist = np.linalg.norm(d, axis=1) - trunks[:, 2]
        j = int(np.argmin(dist))
        dt = max(dist[j], 0.0)
        dirt = d[j] / (np.linalg.norm(d[j]) + 1e-9)
        th = np.linalg.norm(t[:2]) + 1e-9
        align = float((t[:2] / th) @ dirt) * th
    else:
        dt, align = 5.0, 0.0
    f = np.array([t[0], t[1], t[2], r_end * 100.0, flen, bend, e[2] / H, min(dt, 6.0) / 3.0, align,
                  1.0 if is_base else 0.0], dtype=np.float32)
    return f, t


# ---------------------------------------------------------------------------
# Training data: hide known branch segments and ask for completion
# ---------------------------------------------------------------------------

def make_training_set(n_scenes=10, per_edge=3, seed=0):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    species = ["mixed", "conifer", "broadleaf"]
    for si in range(n_scenes):
        cfg = SceneConfig(seed=10_000 + seed * 100 + si, species=species[si % 3],
                          radius_scale=rng.uniform(0.7, 1.2), curvature=rng.uniform(0.04, 0.09))
        sc = generate_scene(cfg)
        for e in sc.edges:
            n = len(e.pts)
            if n < 12:
                continue
            for _ in range(per_edge):
                w = int(rng.integers(4, max(5, n // 2)))
                a = int(rng.integers(0, n - w))
                b = a + w
                noise = rng.normal(0, 0.008, (w, 3))
                seg = e.pts[a:b] + noise
                # outer end -> hidden remainder up to edge end (or next visible window)
                if b < n - 3:
                    stop = int(rng.integers(b + 3, n + 1))
                    q = e.pts[stop - 1]
                    r_end = e.radius[b - 1] * (1 + rng.normal(0, 0.15))
                    f, t = endpoint_features(seg, r_end, False, sc.trunks, cfg.height)
                    X.append(f)
                    Y.append(chord_to_target(seg[-1], t, q))
                # base end -> hidden part back to the trunk / anchor
                if a > 3:
                    sr = seg[::-1]
                    q = e.pts[0]
                    r_end = e.radius[a] * (1 + rng.normal(0, 0.15))
                    f, t = endpoint_features(sr, r_end, True, sc.trunks, cfg.height)
                    X.append(f)
                    Y.append(chord_to_target(sr[-1], t, q))
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)


# ---------------------------------------------------------------------------
# Mixture density network ensemble
# ---------------------------------------------------------------------------

class MDN(nn.Module):
    def __init__(self, d_in=D_IN, d_out=D_OUT, K=3, h=96):
        super().__init__()
        self.K, self.D = K, d_out
        self.body = nn.Sequential(nn.Linear(d_in, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                  nn.Linear(h, h), nn.SiLU())
        self.pi = nn.Linear(h, K)
        self.mu = nn.Linear(h, K * d_out)
        self.ls = nn.Linear(h, K * d_out)

    def forward(self, x):
        h = self.body(x)
        logits = self.pi(h)
        mu = self.mu(h).view(-1, self.K, self.D)
        ls = self.ls(h).view(-1, self.K, self.D).clamp(-4.0, 1.0)
        return logits, mu, ls

    def nll(self, x, y):
        logits, mu, ls = self(x)
        logp = F.log_softmax(logits, -1)
        z = (y[:, None, :] - mu) / ls.exp()
        lg = -0.5 * z ** 2 - ls - 0.5 * math.log(2 * math.pi)
        return -(torch.logsumexp(logp + lg.sum(-1), -1)).mean()


class CompletionEnsemble:
    def __init__(self, E=3, K=3):
        self.E, self.K = E, K
        self.nets = [MDN(K=K) for _ in range(E)]
        self.x_mu = np.zeros(D_IN, np.float32)
        self.x_sd = np.ones(D_IN, np.float32)
        self.history = {"train": [[] for _ in range(E)], "val": [[] for _ in range(E)]}
        self.val_report = {}
        self.trained = False

    # -- training -------------------------------------------------------
    def fit(self, X, Y, epochs=30, lr=3e-3, batch=256, seed=0, progress=None, val_frac=0.12):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(X))
        nv = int(len(X) * val_frac)
        vi, ti = perm[:nv], perm[nv:]
        self.x_mu = X[ti].mean(0)
        self.x_sd = X[ti].std(0) + 1e-6
        self.x_sd[-1] = 1.0
        self.x_mu[-1] = 0.0
        Xn = torch.tensor((X - self.x_mu) / self.x_sd)
        Yt = torch.tensor(Y)
        total = self.E * epochs
        done = 0
        self.history = {"train": [[] for _ in range(self.E)], "val": [[] for _ in range(self.E)]}
        for e_i, net in enumerate(self.nets):
            torch.manual_seed(seed * 31 + e_i)
            # bootstrap resample for ensemble diversity
            boot = torch.tensor(rng.choice(ti, len(ti), replace=True))
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
            for ep in range(epochs):
                net.train()
                order = boot[torch.randperm(len(boot))]
                tl, nb = 0.0, 0
                for s in range(0, len(order), batch):
                    b = order[s:s + batch]
                    loss = net.nll(Xn[b], Yt[b])
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    tl += float(loss.detach())
                    nb += 1
                sched.step()
                net.eval()
                with torch.no_grad():
                    vl = float(net.nll(Xn[vi], Yt[vi]))
                self.history["train"][e_i].append(tl / max(nb, 1))
                self.history["val"][e_i].append(vl)
                done += 1
                if progress:
                    progress(done / total, {"member": e_i, "epoch": ep, "train": tl / max(nb, 1), "val": vl})
        self.trained = True
        self.val_report = self.validate(X[vi], Y[vi])
        return self.history

    def validate(self, X, Y):
        """Probabilistic calibration of the completion decoder (PIT and interval coverage)."""
        samp = self.sample_y(X, 200, np.random.default_rng(1))       # (n,200,3)
        pit = (samp < Y[:, None, :]).mean(1)                           # (n,3)
        lo, hi = np.quantile(samp, 0.05, axis=1), np.quantile(samp, 0.95, axis=1)
        cov90 = ((Y >= lo) & (Y <= hi)).mean(0)
        mean = self.mean_y(X)
        err = np.abs(mean - Y)
        cnt = []
        for d in range(3):
            h, _ = np.histogram(pit[:, d], bins=10, range=(0, 1))
            cnt.append((h / max(len(pit), 1)).tolist())
        l_true = np.exp(Y[:, 0])
        l_pred = np.exp(mean[:, 0])
        ang = np.degrees(np.sqrt(err[:, 1] ** 2 + err[:, 2] ** 2))
        return {
            "n_val": int(len(X)),
            "coverage90": cov90.tolist(),
            "pit_hist": cnt,
            "median_len_err_m": float(np.median(np.abs(l_true - l_pred))),
            "median_dir_err_deg": float(np.median(ang)),
            "scatter_len": {"true": l_true[:400].tolist(), "pred": l_pred[:400].tolist()},
        }

    # -- inference --------------------------------------------------------
    def _forward_all(self, X):
        Xn = torch.tensor((np.asarray(X, np.float32) - self.x_mu) / self.x_sd)
        outs = []
        with torch.no_grad():
            for net in self.nets:
                net.eval()
                lg, mu, ls = net(Xn)
                outs.append((F.softmax(lg, -1).numpy(), mu.numpy(), ls.exp().numpy()))
        return outs

    def mixture(self, X):
        outs = self._forward_all(X)
        pi = np.stack([o[0] for o in outs], 1)      # (n,E,K)
        mu = np.stack([o[1] for o in outs], 1)      # (n,E,K,D)
        sd = np.stack([o[2] for o in outs], 1)
        return pi, mu, sd

    def sample_y(self, X, M, rng, pi=None, mu=None, sd=None):
        if pi is None:
            pi, mu, sd = self.mixture(X)
        n = pi.shape[0]
        out = np.empty((n, M, D_OUT), np.float32)
        for m in range(M):
            e = m % self.E
            p = pi[:, e, :]
            u = rng.random((n, 1))
            k = (np.cumsum(p, 1) < u).sum(1).clip(0, self.K - 1)
            mm = mu[np.arange(n), e, k]
            ss = sd[np.arange(n), e, k]
            out[:, m] = mm + ss * rng.normal(size=mm.shape)
        return out

    def mean_y(self, X, pi=None, mu=None):
        """Deterministic completion: dominant component mean, averaged over members."""
        if pi is None:
            pi, mu, _ = self.mixture(X)
        k = pi.argmax(-1)                          # (n,E)
        n, E = k.shape
        sel = mu[np.arange(n)[:, None], np.arange(E)[None, :], k]   # (n,E,D)
        return sel.mean(1)

    def uncertainty(self, pi, mu, sd):
        """Law of total variance -> (aleatoric, epistemic) per endpoint."""
        m_e = (pi[..., None] * mu).sum(2)                                  # (n,E,D)
        var_e = (pi[..., None] * (sd ** 2 + mu ** 2)).sum(2) - m_e ** 2    # within-member
        alea = var_e.mean(1)                                               # (n,D)
        epi = m_e.var(1)
        return alea, epi

    # -- persistence -------------------------------------------------------
    def save(self, path):
        torch.save({"state": [n.state_dict() for n in self.nets], "x_mu": self.x_mu, "x_sd": self.x_sd,
                    "history": self.history, "val": self.val_report, "E": self.E, "K": self.K}, path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, weights_only=False)
        ens = cls(ck["E"], ck["K"])
        for n, s in zip(ens.nets, ck["state"]):
            n.load_state_dict(s)
        ens.x_mu, ens.x_sd = ck["x_mu"], ck["x_sd"]
        ens.history, ens.val_report = ck["history"], ck["val"]
        ens.trained = True
        return ens


# ---------------------------------------------------------------------------
# Detection memory and fragments
# ---------------------------------------------------------------------------

class DetectionMemory:
    """Accumulated detections of branch points (registered at the estimated pose)."""

    def __init__(self, n_pts, window=None):
        self.pos = np.full((n_pts, 3), np.nan)
        self.last = np.full(n_pts, -10 ** 9)
        self.count = np.zeros(n_pts, int)
        self.window = window

    def update(self, idx, obs, step):
        if len(idx) == 0:
            return
        c = self.count[idx]
        old = self.pos[idx]
        a = np.where(c[:, None] > 0, 0.5, 1.0)
        new = np.where(np.isnan(old), obs, (1 - a) * old + a * obs)
        self.pos[idx] = new
        self.count[idx] += 1
        self.last[idx] = step

    def active(self, step):
        m = self.count > 0
        if self.window is not None:
            m &= (step - self.last) < self.window
        return np.where(m)[0]


def extract_fragments(scene, active_idx, pos, gap=2, smooth=True):
    """Group detections into ordered fragments (oracle grouping by edge, split on gaps)."""
    frags = []
    if len(active_idx) == 0:
        return frags
    e = scene.pt_edge[active_idx]
    order = np.lexsort((scene.pt_idx[active_idx], e))
    ids = active_idx[order]
    ee = scene.pt_edge[ids]
    ii = scene.pt_idx[ids]
    brk = np.where((np.diff(ee) != 0) | (np.diff(ii) > gap + 1))[0] + 1
    for grp in np.split(np.arange(len(ids)), brk):
        g = ids[grp]
        P = pos[g].copy()
        if smooth and len(P) >= 5:
            K = np.ones(3) / 3
            for d in range(3):
                P[1:-1, d] = np.convolve(P[:, d], K, mode="valid")
        frags.append({"idx": g, "edge": int(scene.pt_edge[g[0]]), "pts": P, "r": scene.pt_r[g]})
    return frags


# ---------------------------------------------------------------------------
# Posterior construction
# ---------------------------------------------------------------------------

class Posterior:
    def __init__(self, obs_pts, obs_r, M):
        self.obs_pts = obs_pts.reshape(-1, 3)
        self.obs_r = obs_r.reshape(-1)
        self.M = M
        self.hyp_pts = np.zeros((0, 3))
        self.hyp_r = np.zeros(0)
        self.hyp_m = np.zeros(0, int)
        self.hyp_g = np.zeros(0, int)
        self.groups = []           # per endpoint / bridge: metadata
        self._trees = None
        self._obs_tree = None

    def finalize(self, pts_list, r_list, m_list, g_list):
        if pts_list:
            self.hyp_pts = np.concatenate(pts_list)
            self.hyp_r = np.concatenate(r_list)
            self.hyp_m = np.concatenate(m_list)
            self.hyp_g = np.concatenate(g_list)
        self._trees = None

    @property
    def obs_tree(self):
        if self._obs_tree is None and len(self.obs_pts):
            self._obs_tree = cKDTree(self.obs_pts)
        return self._obs_tree

    def trees(self):
        if self._trees is None:
            self._trees = []
            for m in range(self.M):
                s = self.hyp_m == m
                self._trees.append((cKDTree(self.hyp_pts[s]), self.hyp_r[s]) if s.any() else (None, None))
        return self._trees

    def p_occ(self, X, tol=0.06):
        """Monte-Carlo occupancy marginal (Eq. 11) at query points."""
        X = np.asarray(X).reshape(-1, 3)
        p = np.zeros(len(X))
        if len(X) == 0:
            return p
        obs_hit = np.zeros(len(X), bool)
        if self.obs_tree is not None:
            d, _ = self.obs_tree.query(X, distance_upper_bound=tol)
            obs_hit = d < tol
        cnt = np.zeros(len(X))
        for tr, _ in self.trees():
            if tr is None:
                continue
            d, _ = tr.query(X, distance_upper_bound=tol)
            cnt += d < tol
        p = cnt / max(self.M, 1)
        p[obs_hit] = 1.0
        return p

    def sample_points(self, m):
        s = self.hyp_m == m
        return np.concatenate([self.obs_pts, self.hyp_pts[s]]), np.concatenate([self.obs_r, self.hyp_r[s]])


class PosteriorBuilder:
    """Builds q_theta(G | o_1:t) from fragments + completion ensemble."""

    def __init__(self, ens: CompletionEnsemble, M=16, connectivity=True, diversity=True,
                 confident_spread=0.95, deterministic=False):
        self.ens = ens
        self.M = M if (diversity and not deterministic) else 1
        self.connectivity = connectivity
        self.stochastic = diversity and not deterministic
        self.confident_spread = confident_spread

    def build(self, scene, frags, vmap, trunks_known, rng, complete=True, H=5.0, cam=None, w0=1.6):
        obs_pts = np.concatenate([f["pts"] for f in frags]) if frags else np.zeros((0, 3))
        obs_r = np.concatenate([f["r"] for f in frags]) if frags else np.zeros(0)
        post = Posterior(obs_pts, obs_r, self.M)
        if not complete or not frags:
            post.finalize([], [], [], [])
            return post
        # endpoints of fragments long enough to define a tangent
        ends = []
        for fi, f in enumerate(frags):
            P = f["pts"]
            if len(P) < 3:
                continue
            for side in (0, 1):
                seg = P if side == 1 else P[::-1]
                r_end = float(f["r"][-1] if side == 1 else f["r"][0]) * (1 + rng.normal(0, 0.12))
                ends.append((fi, side, seg, max(r_end, 0.002)))
        if not ends:
            post.finalize([], [], [], [])
            return post
        tk = trunks_known if trunks_known is not None and len(trunks_known) else np.zeros((0, 4))
        # decide base side: end closer to nearest known trunk (or lower, for stems)
        feats, tang, keep = [], [], []
        end_pos = np.array([s[2][-1] for s in ends])
        for i, (fi, side, seg, r_end) in enumerate(ends):
            other = seg[0]
            e = seg[-1]
            if len(tk):
                de = np.min(np.linalg.norm(tk[:, :2] - e[:2], axis=1) - tk[:, 2])
                do = np.min(np.linalg.norm(tk[:, :2] - other[:2], axis=1) - tk[:, 2])
                is_base = de < do
                anchored = de < 0.12
            else:
                is_base = e[2] < other[2]
                anchored = False
            f, t = endpoint_features(seg, r_end, is_base, tk, H)
            # dangling test: unknown space ahead of the endpoint -> completion candidate
            ahead = np.array([e + t * 0.22, e + t * 0.45, e + t * 0.7])
            st = vmap.query(ahead)
            dangling = (not anchored) and bool(np.any(st == UNKNOWN))
            feats.append(f)
            tang.append(t)
            keep.append((dangling, is_base))
        feats = np.array(feats)
        pi, mu, sd = self.ens.mixture(feats)
        alea, epi = self.ens.uncertainty(pi, mu, sd)
        spread = np.sqrt(alea + epi).mean(1)
        if self.stochastic:
            Ys = self.ens.sample_y(feats, self.M, rng, pi, mu, sd)
        else:
            Ys = self.ens.mean_y(feats, pi, mu)[:, None, :]
        pts_l, r_l, m_l, g_l = [], [], [], []
        g = 0
        n_ends = len(ends)
        frag_of = np.array([x[0] for x in ends])
        for i, (fi, side, seg, r_end) in enumerate(ends):
            dangling, is_base = keep[i]
            if not dangling:
                continue
            confident = spread[i] < self.confident_spread
            meta = {"end": end_pos[i].tolist(), "tangent": tang[i].tolist(), "is_base": bool(is_base),
                    "frag": int(fi), "alea": float(alea[i].mean()), "epi": float(epi[i].mean()),
                    "confident": bool(confident), "alpha": pi[i].mean(0).tolist(), "kind": "mdn"}
            if not confident:
                meta["kind"] = "no-confident-completion"
                post.groups.append(meta)
                continue
            e = seg[-1]
            t, n1, n2 = local_frame(tang[i])
            Y = Ys[i]                                           # (M,3)
            Mi = len(Y)
            l = np.clip(np.exp(Y[:, 0]), 0.06, 3.2)
            th1 = np.clip(Y[:, 1], -1.45, 1.45)
            th2 = np.clip(Y[:, 2], -1.45, 1.45)
            u = (np.cos(th2) * np.cos(th1))[:, None] * t + (np.cos(th2) * np.sin(th1))[:, None] * n1 + \
                np.sin(th2)[:, None] * n2
            q = e + u * l[:, None]
            base_flag = np.full(Mi, bool(is_base))
            if self.connectivity and is_base and len(tk):
                d = tk[:, :2] - e[:2]
                dist = np.linalg.norm(d, axis=1)
                j = int(np.argmin(dist - tk[:, 2]))
                dirj = d[j] / (dist[j] + 1e-9)
                th = np.linalg.norm(t[:2]) + 1e-9
                if dist[j] - tk[j, 2] < 1.8 and (t[:2] / th) @ dirj > 0.55:
                    surf = tk[j, :2] - dirj * tk[j, 2]
                    tgt = np.array([surf[0], surf[1], e[2] + t[2] * (dist[j] - tk[j, 2])])
                    msk = rng.random(Mi) < 0.8 if self.stochastic else np.ones(Mi, bool)
                    q[msk] = tgt + (rng.normal(0, 0.05, (int(msk.sum()), 3)) if self.stochastic else 0)
            if self.connectivity and n_ends > 1:
                dd = np.linalg.norm(q[:, None, :] - end_pos[None], axis=2)      # (M,n_ends)
                dd[:, frag_of == fi] = np.inf
                k = dd.argmin(1)
                v = end_pos[k] - e
                ok = (dd[np.arange(Mi), k] < 0.35) & (np.sum(v * t, 1) > 0.4 * np.linalg.norm(v, axis=1))
                q[ok] = end_pos[k[ok]]
            l = np.linalg.norm(q - e, axis=1)
            n = int(np.clip(np.ceil(l.max() * 1.08 / STEP), 2, 90)) + 1
            sv = np.linspace(0, 1, n)[1:]
            c = e + t * (l[:, None] * 0.45)
            S = sv[None, :, None]
            pts = (1 - S) ** 2 * e + 2 * (1 - S) * S * c[:, None, :] + S ** 2 * q[:, None, :]   # (M,n-1,3)
            rad = r_end * ((1 + 0.5 * sv) if is_base else (1 - 0.35 * sv))
            rad = np.maximum(rad, 0.002)
            # evidence contradiction: drop continuation through confirmed-free space where a
            # branch of that radius would have been detected from the current viewpoint
            flat = pts.reshape(-1, 3)
            st = vmap.query(flat).reshape(Mi, -1)
            if cam is not None:
                dist_c = np.linalg.norm(pts - cam, axis=2)
                wpx = 320.0 * 2 * rad[None, :] / np.maximum(dist_c, 0.3)
                pdet = 1 / (1 + np.exp(-(wpx - w0) / 0.35))
                bad = (st == FREE) & (pdet > 0.5)
            else:
                bad = st == FREE
            bad[:, :2] = False
            keepm = np.cumsum(bad, 1) == 0
            mm = np.repeat(np.arange(Mi)[:, None], pts.shape[1], 1)
            rr = np.repeat(rad[None], Mi, 0)
            pts_l.append(pts[keepm])
            r_l.append(rr[keepm])
            m_l.append(mm[keepm])
            g_l.append(np.full(int(keepm.sum()), g))
            meta["group"] = g
            meta["contradicted_frac"] = float(1 - keepm.mean())
            post.groups.append(meta)
            g += 1
        # explicit bridge hypotheses between aligned, nearby fragment ends (visible gaps)
        if self.connectivity and len(ends) > 1:
            T = np.array(tang)
            D = end_pos[None] - end_pos[:, None]
            dist = np.linalg.norm(D, axis=2)
            for a in range(len(ends)):
                for b in range(a + 1, len(ends)):
                    if ends[a][0] == ends[b][0] or dist[a, b] > 0.45 or dist[a, b] < 0.02:
                        continue
                    u = D[a, b] / dist[a, b]
                    al = min(T[a] @ u, -(T[b] @ u))
                    if al < 0.6:
                        continue
                    q = float(np.clip(0.4 + 0.6 * al, 0, 1))
                    P, R = bezier(end_pos[a], T[a], end_pos[b], ends[a][3], False)
                    for m in range(self.M):
                        if self.stochastic and rng.random() > q:
                            continue
                        pts_l.append(P)
                        r_l.append(R)
                        m_l.append(np.full(len(P), m))
                        g_l.append(np.full(len(P), g))
                    post.groups.append({"end": end_pos[a].tolist(), "to": end_pos[b].tolist(), "kind": "bridge",
                                        "q": q, "group": g, "confident": True})
                    g += 1
        post.finalize(pts_l, r_l, m_l, g_l)
        return post


# ---------------------------------------------------------------------------
# Baseline gap bridging (topology-aware segmentation, deterministic)
# ---------------------------------------------------------------------------

def topo_bridge(frags, max_gap=0.3, min_align=0.7):
    ends, tang = [], []
    for fi, f in enumerate(frags):
        P = f["pts"]
        if len(P) < 3:
            continue
        for side in (0, 1):
            seg = P if side == 1 else P[::-1]
            k = min(5, len(seg) - 1)
            t = seg[-1] - seg[-1 - k]
            ends.append((fi, seg[-1], float(f["r"][-1] if side else f["r"][0])))
            tang.append(t / (np.linalg.norm(t) + 1e-9))
    pts, rs, dropped = [], [], set()
    n = len(ends)
    partners = {i: [] for i in range(n)}
    for a in range(n):
        for b in range(a + 1, n):
            if ends[a][0] == ends[b][0]:
                continue
            v = ends[b][1] - ends[a][1]
            d = np.linalg.norm(v)
            if d < 0.02 or d > max_gap:
                continue
            u = v / d
            if min(tang[a] @ u, -(tang[b] @ u)) >= min_align:
                partners[a].append(b)
                partners[b].append(a)
    for a in range(n):
        if len(partners[a]) > 1:          # ambiguous junction -> deliberately dropped
            dropped.add(ends[a][0])
            continue
        for b in partners[a]:
            if b > a and len(partners[b]) == 1:
                P, R = bezier(ends[a][1], tang[a], ends[b][1], ends[a][2], False)
                pts.append(P)
                rs.append(R)
    return pts, rs, dropped


# ---------------------------------------------------------------------------
# Default model management
# ---------------------------------------------------------------------------

_MODEL = None


def model_path():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(root, "models", "completion_mdn.pt")


def train_default(progress=None, n_scenes=12, epochs=30, seed=0):
    t0 = time.time()
    X, Y = make_training_set(n_scenes=n_scenes, seed=seed)
    ens = CompletionEnsemble(E=3, K=3)
    ens.fit(X, Y, epochs=epochs, seed=seed, progress=progress)
    ens.val_report["n_train"] = int(len(X))
    ens.val_report["train_time_s"] = time.time() - t0
    ens.save(model_path())
    global _MODEL
    _MODEL = ens
    return ens


def get_model():
    global _MODEL
    if _MODEL is None:
        p = model_path()
        if os.path.exists(p):
            _MODEL = CompletionEnsemble.load(p)
        else:
            _MODEL = train_default()
    return _MODEL


def set_model(ens):
    global _MODEL
    _MODEL = ens
