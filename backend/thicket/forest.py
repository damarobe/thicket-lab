"""Procedural under-canopy forest generator and sensor models.

Stage (1)-(2) of THICKET: a partially observable forest with tapered
branch graphs (tube model, Eq. 7), foliage occluders, understory stems,
wind-driven branch motion, a stereo/LiDAR detection model, ray casting
and a three-state (unknown / confirmed free / occupied) voxel map.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import numpy as np

# ---------------------------------------------------------------------------
# Scene configuration
# ---------------------------------------------------------------------------


@dataclass
class SceneConfig:
    length: float = 24.0
    width: float = 10.0
    height: float = 5.0
    trunk_spacing: float = 2.1
    trunk_density: float = 0.12          # trunks / m^2 (upper bound via Poisson disc)
    branches_min: int = 3
    branches_max: int = 7
    secondary_prob: float = 0.75
    understory: int = 14                 # thin vertical stems in the flight band
    deadwood: int = 8                    # thin oblique twigs
    foliage_scale: float = 1.0           # occlusion severity multiplier
    radius_scale: float = 1.0            # branch thickness multiplier
    curvature: float = 0.06
    wind: float = 0.0                    # wind-induced branch motion amplitude
    species: str = "mixed"               # mixed | conifer | broadleaf (domain shift)
    seed: int = 0
    step: float = 0.04                   # centreline sample spacing [m]

    def to_dict(self):
        return asdict(self)


START_Z = 2.0


@dataclass
class Edge:
    pts: np.ndarray          # (n,3) centreline
    radius: np.ndarray       # (n,)
    trunk: int               # trunk id, -1 = ground-anchored stem
    level: int               # 0 primary, 1 secondary, 2 stem/deadwood
    parent: int = -1         # parent edge id
    arc0: float = 0.0        # arc length from trunk at edge start


@dataclass
class Scene:
    cfg: SceneConfig
    trunks: np.ndarray                   # (T,4) x, y, radius, height
    edges: list
    pts: np.ndarray                      # (N,3)
    pt_r: np.ndarray                     # (N,)
    pt_edge: np.ndarray                  # (N,)
    pt_idx: np.ndarray                   # (N,) index along its edge
    pt_arc: np.ndarray                   # (N,) arc length from anchor
    foliage: np.ndarray                  # (F,4) x, y, z, radius
    edge_offset: np.ndarray              # (E+1,) start of each edge in pts
    wind_phase: np.ndarray = field(default=None)
    start: np.ndarray = field(default=None)
    goal: np.ndarray = field(default=None)

    @property
    def n_edges(self):
        return len(self.edges)

    def points_at(self, t: float = 0.0) -> np.ndarray:
        """Branch centreline points at time t (wind-induced motion)."""
        w = self.cfg.wind
        if w <= 0:
            return self.pts
        ph = self.wind_phase[self.pt_edge]
        amp = w * 0.055 * np.power(np.maximum(self.pt_arc, 0.0), 1.25)
        om = 2.1
        d = np.stack([np.sin(om * t + ph), np.cos(0.8 * om * t + 1.7 * ph),
                      0.35 * np.sin(1.3 * om * t + 0.5 * ph)], 1)
        return self.pts + amp[:, None] * d

    def summary(self):
        r = self.pt_r * 2000.0
        return {
            "n_trunks": int(len(self.trunks)),
            "n_edges": int(self.n_edges),
            "n_points": int(len(self.pts)),
            "n_foliage": int(len(self.foliage)),
            "frac_thin": float(np.mean(r < 10.0)),
            "frac_mid": float(np.mean((r >= 10.0) & (r < 20.0))),
            "frac_thick": float(np.mean(r >= 20.0)),
        }


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def _poisson_disc(rng, L, W, rmin, n_max, keep_out):
    pts = []
    tries = 0
    while len(pts) < n_max and tries < n_max * 60:
        tries += 1
        p = np.array([rng.uniform(0.3, L - 0.3), rng.uniform(-W / 2 + 0.3, W / 2 - 0.3)])
        if any(np.linalg.norm(p - k) < rr for k, rr in keep_out):
            continue
        if all(np.linalg.norm(p - q) >= rmin for q in pts):
            pts.append(p)
    return np.array(pts).reshape(-1, 2)


def _grow(origin, direction, length, r0, rng, curvature, step, rho, kappa, droop=0.0,
          grow_r_min=0.002):
    n = max(4, int(length / step) + 1)
    d = direction / (np.linalg.norm(direction) + 1e-9)
    p = np.array(origin, dtype=float)
    pts = np.empty((n, 3))
    w = np.zeros(3)
    for i in range(n):
        pts[i] = p
        w = 0.92 * w + rng.normal(0.0, curvature, 3)
        w[2] -= droop
        d = d + w * step * 4.0
        d /= np.linalg.norm(d) + 1e-9
        p = p + d * step
    s = np.linspace(0.0, 1.0, n)
    rad = np.maximum(r0 * np.power(1.0 - rho * s, kappa), grow_r_min)
    return pts, rad


def generate_scene(cfg: SceneConfig) -> Scene:
    rng = np.random.default_rng(cfg.seed)
    L, W, H = cfg.length, cfg.width, cfg.height
    start = np.array([0.6, 0.0, START_Z])
    goal = np.array([L - 0.6, 0.0, START_Z])
    keep = [(start[:2], 1.3), (goal[:2], 1.3)]
    n_max = int(cfg.trunk_density * L * W)
    txy = _poisson_disc(rng, L, W, cfg.trunk_spacing, n_max, keep)
    T = len(txy)
    tr = rng.uniform(0.09, 0.24, T)
    th = np.full(T, H + 1.0)
    trunks = np.column_stack([txy, tr, th])

    sp = cfg.species
    if sp == "conifer":
        el_rng, curv, sec_p, len_rng = (-0.45, 0.05), cfg.curvature * 0.7, 0.9, (0.8, 2.2)
    elif sp == "broadleaf":
        el_rng, curv, sec_p, len_rng = (0.0, 0.65), cfg.curvature * 1.5, 0.8, (1.2, 3.2)
    else:
        el_rng, curv, sec_p, len_rng = (-0.25, 0.45), cfg.curvature, cfg.secondary_prob, (1.0, 2.9)

    edges: list[Edge] = []
    rs = cfg.radius_scale
    for ti in range(T):
        nb = rng.integers(cfg.branches_min, cfg.branches_max + 1)
        heights = np.sort(rng.uniform(0.7, H - 0.3, nb))
        for z0 in heights:
            az = rng.uniform(0, 2 * np.pi)
            el = rng.uniform(*el_rng)
            dvec = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
            o = np.array([txy[ti, 0], txy[ti, 1], z0]) + tr[ti] * np.array([np.cos(az), np.sin(az), 0])
            length = rng.uniform(*len_rng)
            r0 = rng.uniform(0.009, 0.028) * rs
            pts, rad = _grow(o, dvec, length, r0, rng, curv, cfg.step,
                             rho=rng.uniform(0.7, 0.9), kappa=rng.uniform(0.8, 1.3), droop=0.004,
                             grow_r_min=0.002)
            pid = len(edges)
            edges.append(Edge(pts, rad, ti, 0, -1, 0.0))
            # secondary branches
            nsec = rng.integers(0, 3) if rng.random() < sec_p else 0
            for _ in range(nsec):
                k = int(rng.uniform(0.25, 0.8) * len(pts))
                tdir = pts[min(k + 1, len(pts) - 1)] - pts[max(k - 1, 0)]
                tdir /= np.linalg.norm(tdir) + 1e-9
                perp = np.cross(tdir, rng.normal(size=3))
                perp /= np.linalg.norm(perp) + 1e-9
                ang = rng.uniform(0.5, 1.1)
                d2 = np.cos(ang) * tdir + np.sin(ang) * perp
                l2 = rng.uniform(0.35, 1.2)
                p2, r2 = _grow(pts[k], d2, l2, max(rad[k] * 0.65, 0.0022), rng, curv * 1.2, cfg.step,
                               rho=0.6, kappa=1.0, droop=0.003, grow_r_min=0.002)
                edges.append(Edge(p2, r2, ti, 1, pid, k * cfg.step))
    # understory stems (thin, vertical-ish, ground anchored)
    for _ in range(cfg.understory):
        p0 = np.array([rng.uniform(1.6, L - 1.6), rng.uniform(-W / 2 + 0.5, W / 2 - 0.5), 0.0])
        d = np.array([rng.normal(0, 0.12), rng.normal(0, 0.12), 1.0])
        h = rng.uniform(1.6, 3.6)
        pts, rad = _grow(p0, d, h, rng.uniform(0.003, 0.0065) * rs, rng, curv * 0.6, cfg.step,
                         rho=0.5, kappa=1.0, grow_r_min=0.002)
        edges.append(Edge(pts, rad, -1, 2, -1, 0.0))
    # deadwood / leaning twigs crossing the flight band
    for _ in range(cfg.deadwood):
        if T == 0:
            break
        ti = rng.integers(0, T)
        z0 = rng.uniform(1.2, 3.2)
        az = rng.uniform(0, 2 * np.pi)
        o = np.array([txy[ti, 0], txy[ti, 1], z0]) + tr[ti] * np.array([np.cos(az), np.sin(az), 0])
        d = np.array([np.cos(az), np.sin(az), rng.uniform(-0.5, 0.1)])
        pts, rad = _grow(o, d, rng.uniform(0.9, 2.2), rng.uniform(0.0035, 0.007) * rs, rng, curv,
                         cfg.step, rho=0.5, kappa=1.0, grow_r_min=0.002)
        edges.append(Edge(pts, rad, ti, 2, -1, 0.0))

    # prune: keep inside volume, keep start/goal clear, drop tiny edges
    kept: list[Edge] = []
    for e in edges:
        p = e.pts
        ok = (p[:, 0] > 0.0) & (p[:, 0] < L) & (np.abs(p[:, 1]) < W / 2) & (p[:, 2] > 0.05) & (p[:, 2] < H + 0.5)
        ok &= np.linalg.norm(p - start, axis=1) > 1.0
        ok &= np.linalg.norm(p - goal, axis=1) > 1.0
        bad = np.where(~ok)[0]
        n = bad[0] if len(bad) else len(p)
        if n >= 5:
            kept.append(Edge(p[:n].copy(), e.radius[:n].copy(), e.trunk, e.level, e.parent, e.arc0))
    edges = kept

    # foliage clumps (occluders)
    fol = []
    fs = cfg.foliage_scale
    for e in edges:
        if e.level == 2:
            continue
        if rng.random() < min(0.95, 0.55 * fs):
            c = e.pts[-1] + rng.normal(0, 0.12, 3)
            fol.append([*c, rng.uniform(0.22, 0.5) * (0.75 + 0.25 * fs)])
        nmid = rng.poisson(0.55 * fs)
        for _ in range(nmid):
            k = rng.integers(len(e.pts) // 3, len(e.pts))
            c = e.pts[k] + rng.normal(0, 0.18, 3)
            fol.append([*c, rng.uniform(0.18, 0.42) * (0.8 + 0.2 * fs)])
    foliage = np.array(fol).reshape(-1, 4)
    if len(foliage):
        f_ok = (np.linalg.norm(foliage[:, :3] - start, axis=1) > foliage[:, 3] + 0.9) & \
               (np.linalg.norm(foliage[:, :3] - goal, axis=1) > foliage[:, 3] + 0.9)
        foliage = foliage[f_ok]

    # flatten
    off = np.zeros(len(edges) + 1, dtype=int)
    for i, e in enumerate(edges):
        off[i + 1] = off[i] + len(e.pts)
    N = off[-1]
    pts = np.empty((N, 3))
    pr = np.empty(N)
    pe = np.empty(N, dtype=int)
    pi = np.empty(N, dtype=int)
    pa = np.empty(N)
    for i, e in enumerate(edges):
        a, b = off[i], off[i + 1]
        pts[a:b] = e.pts
        pr[a:b] = e.radius
        pe[a:b] = i
        pi[a:b] = np.arange(b - a)
        pa[a:b] = e.arc0 + np.arange(b - a) * cfg.step
    phase = rng.uniform(0, 2 * np.pi, len(edges))
    return Scene(cfg, trunks, edges, pts, pr, pe, pi, pa, foliage, off, phase, start, goal)


# ---------------------------------------------------------------------------
# Sensors
# ---------------------------------------------------------------------------

@dataclass
class SensorModel:
    kind: str = "stereo"          # stereo | lidar
    fov_h: float = np.radians(90)
    fov_v: float = np.radians(70)
    range_max: float = 8.0
    focal: float = 320.0          # px (640x480)
    w0: float = 1.6               # px width at 50 % detection (encoder quality)
    w_soft: float = 0.35
    hole_rate: float = 0.04       # depth-hole / dropout rate
    noise0: float = 0.006
    noise2: float = 0.0016        # sigma = noise0 + noise2*d^2
    lidar_res: float = 0.0035     # rad
    reg_offset: float = 0.0       # stereo-IMU time offset [s] (registration error)


def camera_frame(yaw: float):
    fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    left = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    return fwd, left


def in_fov(pts, cam, yaw, sensor: SensorModel):
    d = pts - cam
    dist = np.linalg.norm(d, axis=1)
    if sensor.kind == "lidar":
        horiz = np.linalg.norm(d[:, :2], axis=1)
        el = np.arctan2(d[:, 2], horiz + 1e-9)
        m = (dist < sensor.range_max) & (np.abs(el) < np.radians(32)) & (dist > 0.2)
        return m, dist, dist
    fwd, left = camera_frame(yaw)
    x = d @ fwd
    y = d @ left
    m = (x > 0.15) & (dist < sensor.range_max)
    m &= np.abs(np.arctan2(y, x)) < sensor.fov_h / 2
    m &= np.abs(np.arctan2(d[:, 2], np.sqrt(x ** 2 + y ** 2) + 1e-9)) < sensor.fov_v / 2
    return m, x, dist


def segment_occluded(cam, P, trunks, foliage, margin=0.05):
    """True where the segment cam->P is blocked by a trunk or a foliage clump."""
    n = len(P)
    occ = np.zeros(n, dtype=bool)
    if n == 0:
        return occ
    D = P - cam
    seglen = np.linalg.norm(D, axis=1) + 1e-9
    if len(trunks):
        dxy = D[:, :2]
        l2 = np.sum(dxy ** 2, 1) + 1e-12
        v = trunks[:, :2] - cam[:2]                      # (T,2)
        u = (dxy @ v.T) / l2[:, None]                     # (n,T)
        u = np.clip(u, 0.0, 1.0)
        cx = cam[0] + u * dxy[:, 0:1]
        cy = cam[1] + u * dxy[:, 1:2]
        dist = np.sqrt((cx - trunks[None, :, 0]) ** 2 + (cy - trunks[None, :, 1]) ** 2)
        zu = cam[2] + u * D[:, 2:3]
        ulim = 1.0 - margin / seglen[:, None]
        occ |= np.any((dist < trunks[None, :, 2]) & (u < ulim) & (zu < trunks[None, :, 3]), axis=1)
    if len(foliage):
        S = foliage[:, :3]
        l2 = seglen ** 2
        u = (D @ (S - cam).T) / l2[:, None]
        u = np.clip(u, 0.0, 1.0)
        cl = cam[None, None, :] + u[:, :, None] * D[:, None, :]
        dist = np.linalg.norm(cl - S[None], axis=2)
        occ |= np.any(dist < foliage[None, :, 3], axis=1)
    return occ


def visibility(scene: Scene, cam, yaw, sensor: SensorModel, pts=None):
    """Returns (in_fov mask, visible mask, depth, range) for branch points."""
    if pts is None:
        pts = scene.pts
    m, depth, dist = in_fov(pts, cam, yaw, sensor)
    vis = np.zeros(len(pts), dtype=bool)
    idx = np.where(m)[0]
    if len(idx):
        vis[idx] = ~segment_occluded(cam, pts[idx], scene.trunks, scene.foliage)
    return m, vis, depth, dist


def detection_prob(scene: Scene, idx, depth, dist, sensor: SensorModel):
    r = scene.pt_r[idx]
    if sensor.kind == "lidar":
        p = np.clip(2 * r / (dist[idx] * sensor.lidar_res + 1e-9), 0, 1) * 0.92
    else:
        wpx = sensor.focal * 2 * r / np.maximum(depth[idx], 0.2)
        p = 1.0 / (1.0 + np.exp(-(wpx - sensor.w0) / sensor.w_soft))
    return p * (1.0 - sensor.hole_rate)


def detect(scene: Scene, cam, yaw, sensor: SensorModel, rng, t=0.0, vel=None):
    """Simulate one frame of branch detections.

    Returns indices of detected GT points, noisy observed positions (sensor-relative,
    expressed in the true world frame), and the per-point state code for display:
    0 out of FOV, 1 occluded, 2 visible-missed, 3 detected.
    """
    pts_t = scene.points_at(t)
    m, vis, depth, dist = visibility(scene, cam, yaw, sensor, pts_t)
    idx = np.where(vis)[0]
    p = detection_prob(scene, idx, depth, dist, sensor)
    det = idx[rng.random(len(idx)) < p]
    d = pts_t[det] - cam
    rr = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    ray = d / rr
    sig = sensor.noise0 + sensor.noise2 * rr[:, 0] ** 2
    if sensor.kind == "lidar":
        sig = np.full(len(det), 0.02)
    noise = ray * rng.normal(0, 1, (len(det), 1)) * sig[:, None] + rng.normal(0, 0.25, (len(det), 3)) * sig[:, None]
    obs = pts_t[det] + noise
    if sensor.reg_offset and vel is not None:
        obs = obs + np.asarray(vel) * sensor.reg_offset + 0.03
    state = np.zeros(len(pts_t), dtype=np.int8)
    state[m] = 1
    state[vis] = 2
    state[det] = 3
    return det, obs, state


def trunk_visible(scene: Scene, cam, yaw, sensor: SensorModel, heights=(-0.9, 0.0, 0.7)):
    """Trunks whose stem is in view at any of several heights and not fully hidden."""
    T = len(scene.trunks)
    if T == 0:
        return np.zeros(0, dtype=bool)
    vis = np.zeros(T, dtype=bool)
    for dz in heights:
        zz = np.clip(cam[2] + dz, 0.3, None)
        P = np.column_stack([scene.trunks[:, :2], np.full(T, zz)])
        m, _, _ = in_fov(P, cam, yaw, sensor)
        idx = np.where(m & ~vis)[0]
        if len(idx):
            D = P[idx] - cam
            Dn = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-9)
            tgt = P[idx] - Dn * (scene.trunks[idx, 2:3] + 0.06)
            occ = segment_occluded(cam, tgt, scene.trunks, scene.foliage, margin=0.02)
            vis[idx] = ~occ
    return vis


# ---------------------------------------------------------------------------
# Ray casting + three-state voxel map
# ---------------------------------------------------------------------------

UNKNOWN, FREE, OCC = 0, 1, 2


class VoxelMap:
    def __init__(self, cfg: SceneConfig, res=0.2):
        self.res = res
        self.origin = np.array([-1.0, -cfg.width / 2 - 1.0, 0.0])
        ext = np.array([cfg.length + 2.0, cfg.width + 2.0, cfg.height + 0.5])
        self.shape = np.ceil(ext / res).astype(int)
        self.state = np.zeros(self.shape, dtype=np.int8)

    def index(self, P):
        ijk = np.floor((np.asarray(P) - self.origin) / self.res).astype(int)
        ok = np.all((ijk >= 0) & (ijk < self.shape), axis=1)
        return ijk, ok

    def query(self, P):
        ijk, ok = self.index(P)
        out = np.full(len(ijk), UNKNOWN, dtype=np.int8)
        if ok.any():
            v = ijk[ok]
            out[ok] = self.state[v[:, 0], v[:, 1], v[:, 2]]
        return out

    def mark(self, P, value, override=False):
        ijk, ok = self.index(P)
        v = ijk[ok]
        if len(v) == 0:
            return
        if override:
            self.state[v[:, 0], v[:, 1], v[:, 2]] = value
        else:
            cur = self.state[v[:, 0], v[:, 1], v[:, 2]]
            keep = cur != OCC
            v = v[keep]
            self.state[v[:, 0], v[:, 1], v[:, 2]] = value

    def centers(self, value):
        ijk = np.argwhere(self.state == value)
        return self.origin + (ijk + 0.5) * self.res

    def seen_fraction(self, P):
        return float(np.mean(self.query(P) != UNKNOWN)) if len(P) else 1.0


def ray_dirs(yaw, sensor: SensorModel, nh=36, nv=24):
    if sensor.kind == "lidar":
        az = np.linspace(-np.pi, np.pi, nh * 2, endpoint=False)
        el = np.linspace(-np.radians(30), np.radians(30), nv)
    else:
        az = yaw + np.linspace(-sensor.fov_h / 2, sensor.fov_h / 2, nh)
        el = np.linspace(-sensor.fov_v / 2, sensor.fov_v / 2, nv)
    A, E = np.meshgrid(az, el)
    A, E = A.ravel(), E.ravel()
    return np.column_stack([np.cos(A) * np.cos(E), np.sin(A) * np.cos(E), np.sin(E)])


def cast(scene: Scene, cam, dirs, rmax, sensor: SensorModel = None, rng=None):
    """First-hit distance along each ray against trunks, foliage and ground."""
    n = len(dirs)
    t = np.full(n, rmax)
    hit = np.zeros(n, dtype=bool)
    if len(scene.trunks):
        dx, dy = dirs[:, 0:1], dirs[:, 1:2]
        a = dx ** 2 + dy ** 2 + 1e-12
        ox = cam[0] - scene.trunks[None, :, 0]
        oy = cam[1] - scene.trunks[None, :, 1]
        b = 2 * (dx * ox + dy * oy)
        c = ox ** 2 + oy ** 2 - scene.trunks[None, :, 2] ** 2
        disc = b ** 2 - 4 * a * c
        tt = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), np.inf)
        tt = np.where(tt > 0.05, tt, np.inf)
        tm = tt.min(1)
        upd = tm < t
        t[upd] = tm[upd]
        hit |= upd
    if len(scene.foliage):
        S = scene.foliage[:, :3]
        oc = cam - S                                   # (F,3)
        b = 2 * dirs @ oc.T                            # (n,F)
        c = np.sum(oc ** 2, 1) - scene.foliage[:, 3] ** 2
        disc = b ** 2 - 4 * c[None]
        tt = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / 2, np.inf)
        tt = np.where(tt > 0.05, tt, np.inf)
        tm = tt.min(1)
        upd = tm < t
        t[upd] = tm[upd]
        hit |= upd
    dz = dirs[:, 2]
    tg = np.where(dz < -1e-6, -cam[2] / np.where(dz < -1e-6, dz, -1), np.inf)
    upd = tg < t
    t[upd] = tg[upd]
    hit |= upd
    if sensor is not None and rng is not None and sensor.hole_rate > 0:
        # depth holes: ray returns nothing -> carves nothing
        holes = rng.random(n) < sensor.hole_rate * 1.5
        t[holes] = 0.0
        hit[holes] = False
    return t, hit


def carve(vmap: VoxelMap, scene: Scene, cam_true, cam_est, yaw, sensor: SensorModel, rng,
          nh=36, nv=24, step=0.1):
    """Free-space carving: sensor measures relative ranges, registered at the estimated pose."""
    dirs = ray_dirs(yaw, sensor, nh, nv)
    t, hit = cast(scene, cam_true, dirs, sensor.range_max, sensor, rng)
    ts = np.arange(0.2, sensor.range_max, step)
    T = ts[None, :]
    valid = T < (t[:, None] - 0.15)
    P = cam_est[None, None, :] + dirs[:, None, :] * T[..., None]
    vmap.mark(P[valid], FREE)
    hp = cam_est + dirs[hit] * t[hit, None]
    vmap.mark(hp, OCC, override=True)
    return dirs, t, hit
