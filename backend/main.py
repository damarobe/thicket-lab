"""THICKET Lab - FastAPI backend.

Run:  python run.py   (or)   uvicorn backend.main:app --port 8000
"""
from __future__ import annotations

import os
import sys
import math
import time
import uuid
import threading
import traceback
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
from thicket.forest import SceneConfig, SensorModel, generate_scene, UNKNOWN, FREE, OCC, in_fov  # noqa: E402
from thicket import posterior as post_mod  # noqa: E402
from thicket.posterior import get_model, train_default  # noqa: E402
from thicket import navigation as nav  # noqa: E402
from thicket import experiments as ex  # noqa: E402
from thicket.localization import localization_run  # noqa: E402
from thicket.paper_reference import PAPER  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONT = os.path.join(ROOT, "frontend")

app = FastAPI(title="THICKET Lab", version="1.0.0",
              description="Topology-aware hidden-branch beliefs and counterfactual active perception - "
                          "interactive implementation and replication")
app.add_middleware(GZipMiddleware, minimum_size=2048)


def r3(a, nd=3):
    return np.round(np.asarray(a, float), nd).tolist()


def clean(o):
    """Make numpy / NaN content JSON-safe."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


# ---------------------------------------------------------------------------
# Background jobs
# ---------------------------------------------------------------------------

JOBS: dict = {}
LOCK = threading.Lock()


def start_job(kind, fn):
    jid = uuid.uuid4().hex[:10]
    JOBS[jid] = {"id": jid, "kind": kind, "status": "running", "progress": 0.0, "stage": "", "result": None,
                 "error": None, "started": time.time(), "log": []}

    def progress(f, stage="", info=None):
        j = JOBS[jid]
        j["progress"] = float(min(max(f, 0.0), 1.0))
        if stage:
            j["stage"] = stage
        if info is not None:
            j["log"].append(info)
            if len(j["log"]) > 400:
                j["log"] = j["log"][-400:]

    def run():
        try:
            res = fn(progress)
            JOBS[jid]["result"] = clean(res)
            JOBS[jid]["status"] = "done"
            JOBS[jid]["progress"] = 1.0
        except Exception as e:  # pragma: no cover
            JOBS[jid]["status"] = "error"
            JOBS[jid]["error"] = f"{e}\n{traceback.format_exc()}"
        JOBS[jid]["elapsed"] = time.time() - JOBS[jid]["started"]

    threading.Thread(target=run, daemon=True).start()
    return jid


@app.get("/api/jobs/{jid}")
def job_status(jid: str, include_result: bool = True):
    j = JOBS.get(jid)
    if not j:
        raise HTTPException(404, "unknown job")
    out = {k: v for k, v in j.items() if k != "result" or include_result}
    out["elapsed"] = time.time() - j["started"] if j["status"] == "running" else j.get("elapsed")
    return JSONResponse(out)


# ---------------------------------------------------------------------------
# Status / reference
# ---------------------------------------------------------------------------

@app.get("/api/status")
def status():
    m = post_mod._MODEL
    return {
        "torch": torch.__version__, "device": "cuda" if torch.cuda.is_available() else "cpu",
        "model_on_disk": os.path.exists(post_mod.model_path()), "model_loaded": m is not None,
        "results": os.path.exists(ex.RESULTS),
        "results_time": time.ctime(os.path.getmtime(ex.RESULTS)) if os.path.exists(ex.RESULTS) else None,
        "cpu": os.cpu_count(),
        "methods": {k: v["label"] for k, v in nav.METHODS.items()},
        "stress": {k: v[1] for k, v in nav.STRESS.items()},
        "ablations": {k: v[1] for k, v in nav.ABLATIONS.items()},
        "perception_methods": {k: v["label"] for k, v in ex.P_METHODS.items()},
    }


@app.get("/api/paper")
def paper():
    return PAPER


# ---------------------------------------------------------------------------
# Forest belief (stages 1-3)
# ---------------------------------------------------------------------------

class SceneReq(BaseModel):
    seed: int = 11
    trunk_density: float = 0.11
    foliage_scale: float = 1.0
    radius_scale: float = 1.0
    wind: float = 0.0
    species: str = "mixed"
    understory: int = 12
    cam_x: float = 2.4
    cam_y: float = 0.0
    cam_z: float = 2.0
    yaw_deg: float = 0.0
    n_views: int = 4
    method: str = "thicket"
    M: int = 16
    hole_rate: float = 0.04


SCENES: dict = {}


def _perceive(req: SceneReq):
    cfg = SceneConfig(seed=req.seed, trunk_density=req.trunk_density, foliage_scale=req.foliage_scale,
                      radius_scale=req.radius_scale, wind=req.wind, species=req.species, understory=req.understory)
    sc = generate_scene(cfg)
    mcfg = dict(ex.P_METHODS.get(req.method, ex.P_METHODS["thicket"]))
    n = max(1, req.n_views)
    xs = np.linspace(max(0.6, req.cam_x - 2.1), req.cam_x, n)
    views = [(float(x), float(req.cam_y)) for x in xs]
    ens = get_model()
    R = ex.perceive(sc, mcfg, seed=req.seed, ens=ens, M=req.M, return_state=True, views=views, hole=req.hole_rate)
    return sc, mcfg, R


def _view_payload(sc, mcfg, R, req, sid):
    post = R["post"]
    vmap = R["vmap"]
    cam = np.array([req.cam_x, req.cam_y, req.cam_z])
    # unknown voxels in the camera's neighbourhood (display)
    unk = vmap.centers(UNKNOWN)
    box = (unk[:, 0] > req.cam_x - 0.5) & (unk[:, 0] < req.cam_x + 8.5) & (np.abs(unk[:, 1] - req.cam_y) < 4.2) & \
          (unk[:, 2] > 0.4) & (unk[:, 2] < 4.4)
    unk = unk[box]
    m_f, _, _ = in_fov(unk, cam, math.radians(req.yaw_deg), SensorModel())
    unk = unk[m_f]
    if len(unk) > 5000:
        unk = unk[np.random.default_rng(0).choice(len(unk), 5000, replace=False)]
    occ = vmap.centers(OCC)
    occ = occ[np.linalg.norm(occ - cam, axis=1) < 9]
    # occupancy slice at flight altitude: p_occ, unknown mask, floored p~ (Eq. 12)
    xs = np.arange(req.cam_x - 0.5, req.cam_x + 8.0, 0.1)
    ys = np.arange(req.cam_y - 3.5, req.cam_y + 3.5, 0.1)
    Xg, Yg = np.meshgrid(xs, ys)
    Q = np.column_stack([Xg.ravel(), Yg.ravel(), np.full(Xg.size, req.cam_z)])
    p = post.p_occ(Q, tol=0.1).reshape(Xg.shape)
    st = vmap.query(Q).reshape(Xg.shape)
    pU = nav.P.p_U * 10
    pt = np.maximum(p, pU * (st == UNKNOWN))
    met = ex.perception_metrics(sc, mcfg, R)
    hyp_sel = np.arange(len(post.hyp_pts))
    if len(hyp_sel) > 9000:
        hyp_sel = np.random.default_rng(1).choice(len(hyp_sel), 9000, replace=False)
    groups = post.groups
    # endpoint uncertainty decomposition
    unc = [{"alea": g["alea"], "epi": g["epi"], "kind": g["kind"], "confident": g["confident"],
            "is_base": g["is_base"]} for g in groups if g.get("kind") in ("mdn", "no-confident-completion")]
    payload = {
        "id": sid,
        "scene": nav.scene_payload(sc),
        "state": R["state"].tolist(),
        "obs": r3(post.obs_pts), "hyp": r3(post.hyp_pts[hyp_sel]), "hyp_m": post.hyp_m[hyp_sel].tolist(),
        "hyp_g": post.hyp_g[hyp_sel].tolist(), "M": post.M,
        "groups": groups, "unknown": r3(unk, 2), "occupied": r3(occ, 2),
        "cam": cam.tolist(), "yaw": req.yaw_deg,
        "slice": {"x": r3(xs, 2), "y": r3(ys, 2), "p": r3(p, 3), "unknown": (st == UNKNOWN).astype(int).tolist(),
                  "ptilde": r3(pt, 3), "z": req.cam_z},
        "metrics": met, "uncertainty": unc,
        "trunks_known": r3(R["trunks_known"]),
        "method": mcfg["label"],
        "counts": {"observed": int(len(post.obs_pts)), "hyp_points": int(len(post.hyp_pts)),
                   "groups": len([g for g in groups if g.get("kind") == "mdn"]),
                   "bridges": len([g for g in groups if g.get("kind") == "bridge"]),
                   "no_confident": len([g for g in groups if g.get("kind") == "no-confident-completion"]),
                   "unknown_voxels": int((vmap.state == UNKNOWN).sum()), "free_voxels": int((vmap.state == FREE).sum())},
    }
    return payload


@app.post("/api/scene")
def scene(req: SceneReq):
    t0 = time.time()
    sc, mcfg, R = _perceive(req)
    sid = uuid.uuid4().hex[:8]
    SCENES[sid] = {"scene": sc, "mcfg": mcfg, "R": R, "req": req}
    if len(SCENES) > 12:
        SCENES.pop(next(iter(SCENES)))
    out = _view_payload(sc, mcfg, R, req, sid)
    out["elapsed_ms"] = (time.time() - t0) * 1000
    return JSONResponse(clean(out))


# ---------------------------------------------------------------------------
# Counterfactual active perception (stage 5)
# ---------------------------------------------------------------------------

class ActiveReq(BaseModel):
    id: str
    corridor_lateral: float = 0.0
    corridor_length: float = 5.0
    execute: bool = False
    choice: Optional[str] = None


def _corridor(cam, lat, length):
    s = np.linspace(0, 1, 16)[:, None]
    end = cam + np.array([length, lat, 0.0])
    ctrl = cam + np.array([length * 0.4, 0, 0])
    return (1 - s) ** 2 * cam + 2 * (1 - s) * s * ctrl + s ** 2 * end


@app.post("/api/active")
def active(req: ActiveReq):
    S = SCENES.get(req.id)
    if S is None:
        raise HTTPException(404, "scene expired - regenerate")
    sc, mcfg, R, sreq = S["scene"], S["mcfg"], S["R"], S["req"]
    post, vmap = R["post"], R["vmap"]
    cam = np.array([sreq.cam_x, sreq.cam_y, sreq.cam_z])
    yaw = math.radians(sreq.yaw_deg)
    corr = _corridor(cam, req.corridor_lateral, req.corridor_length)
    tk = R["trunks_known"][:, :3] if len(R["trunks_known"]) else np.zeros((0, 3))
    m = nav.method_cfg("thicket")
    Rc = nav.P.r_A + 0.08
    sensor = SensorModel(w0=mcfg["w0"])
    rng = np.random.default_rng(sreq.seed + 11)
    best, scored, amb = nav.plan_active(cam, yaw, post, corr, tk, vmap, sensor, m, Rc, cam + np.array([20, 0, 0]),
                                        sc.cfg.width, sc.cfg.length, rng)
    H0 = float(sum(h for (_, h) in amb.values()))
    crit = sorted(amb.keys())
    crit_mask = np.isin(post.hyp_g, crit)
    sel = np.where(crit_mask)[0]
    if len(sel) > 5000:
        sel = rng.choice(sel, 5000, replace=False)
    out = {"corridor": r3(corr), "scored": scored, "best": best, "H_corridor": H0,
           "critical_groups": [{"group": g, "q": q, "H": h} for g, (q, h) in amb.items()],
           "crit_pts": r3(post.hyp_pts[sel]), "crit_m": post.hyp_m[sel].tolist(), "R": Rc}
    if req.execute and scored:
        pick = next((s for s in scored if s["name"] == req.choice), None) if req.choice else best
        if pick is None:
            pick = max(scored, key=lambda s: s["Q"])
        # actually observe from the new viewpoint and rebuild the posterior
        from thicket.forest import detect, carve, trunk_visible
        from thicket.posterior import DetectionMemory, extract_fragments, PosteriorBuilder
        q = np.array(pick["pos"])
        yq = pick["yaw"]
        sens = SensorModel(w0=mcfg["w0"])
        mem = R.get("mem")
        # reconstruct memory from fragments (positions) and add the new frame
        mem = DetectionMemory(len(sc.pts))
        for f in R["frags"]:
            mem.update(f["idx"], f["pts"], 0)
        det, obs, st = detect(sc, q, yq, sens, rng)
        mem.update(det, obs, 1)
        carve(vmap, sc, q, q, yq, sens, rng, nh=60, nv=40)
        tv = trunk_visible(sc, q, yq, sens)
        tkn = np.unique(np.vstack([R["trunks_known"], sc.trunks[tv]]), axis=0) if len(R["trunks_known"]) else sc.trunks[tv]
        frags = extract_fragments(sc, mem.active(2), mem.pos)
        b = PosteriorBuilder(get_model(), M=post.M, connectivity=True, diversity=post.M > 1)
        new_post = b.build(sc, frags, vmap, tkn, rng, complete=True, cam=q, w0=sens.w0)
        amb2 = nav.corridor_ambiguity(new_post, corr, Rc)
        H1 = float(sum(h for (_, h) in amb2.values()))
        R2 = dict(R)
        R2.update({"post": new_post, "frags": frags, "vmap": vmap, "trunks_known": tkn,
                   "covered": R["covered"] | (st >= 1), "observable": R["observable"] | (st >= 2), "state": st})
        S["R"] = R2
        met = ex.perception_metrics(sc, mcfg, R2)
        hs = np.arange(len(new_post.hyp_pts))
        if len(hs) > 9000:
            hs = rng.choice(hs, 9000, replace=False)
        out.update({"executed": pick, "H_after": H1, "new_view": q.tolist(), "new_yaw": yq,
                    "obs": r3(new_post.obs_pts), "hyp": r3(new_post.hyp_pts[hs]), "hyp_m": new_post.hyp_m[hs].tolist(),
                    "metrics_after": met, "n_detected_new": int(len(det)), "state": st.tolist()})
    return JSONResponse(clean(out))


# ---------------------------------------------------------------------------
# Localization (stage 4)
# ---------------------------------------------------------------------------

class LocReq(BaseModel):
    seed: int = 3
    perturb: float = 0.06
    blackout_start: int = 46
    blackout_len: int = 12
    odo: str = "vins"
    trunk_density: float = 0.09


@app.post("/api/localize")
def localize(req: LocReq):
    sc = generate_scene(nav.scene_for(req.seed, base={"trunk_density": req.trunk_density}))
    bo = (req.blackout_start, req.blackout_start + req.blackout_len) if req.blackout_len > 0 else None
    out = localization_run(sc, seed=req.seed, perturb=req.perturb, blackout=bo, odo_kind=req.odo)
    return JSONResponse(clean(out))


# ---------------------------------------------------------------------------
# Closed-loop navigation (stages 1-6)
# ---------------------------------------------------------------------------

class NavReq(BaseModel):
    method: str = "thicket"
    seed: int = 4
    stress: str = "nominal"
    ablation: str = "full"
    field_proxy: bool = False


@app.post("/api/navigate")
def navigate(req: NavReq):
    def fn(progress):
        stress = dict(nav.FIELD_PROXY) if req.field_proxy else dict(nav.STRESS.get(req.stress, ({}, ""))[0])
        ov = nav.ABLATIONS.get(req.ablation, ({}, ""))[0] if req.method == "thicket" else {}
        cfg = nav.method_cfg(req.method, ov)
        progress(0.05, "simulating")
        o = nav.run_episode(nav.scene_for(7000 + req.seed, stress), cfg, get_model(), seed=req.seed, stress=stress,
                            record=True)
        o.pop("lat", None)
        st = o.pop("stage")
        o["stage_ms"] = {k: float(np.mean(v) * 1000) if v else 0 for k, v in st.items()}
        o["calib"] = o["calib"][:400]
        o["label"] = cfg["label"]
        return o
    return {"job": start_job("navigate", fn)}


# ---------------------------------------------------------------------------
# Model training (PyTorch MDN ensemble)
# ---------------------------------------------------------------------------

class TrainReq(BaseModel):
    n_scenes: int = Field(12, ge=2, le=60)
    epochs: int = Field(30, ge=2, le=200)
    seed: int = 0


@app.post("/api/train")
def train(req: TrainReq):
    def fn(progress):
        def pg(f, info):
            progress(0.1 + 0.9 * f, f"member {info['member'] + 1} epoch {info['epoch'] + 1}", info)
        progress(0.02, "generating masked-branch training set")
        ens = train_default(progress=pg, n_scenes=req.n_scenes, epochs=req.epochs, seed=req.seed)
        return {"history": ens.history, "val": ens.val_report}
    return {"job": start_job("train", fn)}


@app.get("/api/model")
def model_info():
    ens = get_model()
    return JSONResponse(clean({"history": ens.history, "val": ens.val_report, "E": ens.E, "K": ens.K,
                               "params": int(sum(p.numel() for n in ens.nets for p in n.parameters()))}))


# ---------------------------------------------------------------------------
# Replication
# ---------------------------------------------------------------------------

class RepReq(BaseModel):
    mode: str = "quick"
    sections: Optional[list] = None
    workers: Optional[int] = None


@app.post("/api/replicate")
def replicate(req: RepReq):
    if req.mode not in ex.MODES:
        raise HTTPException(400, "mode must be quick | standard | full")

    def fn(progress):
        get_model()
        r = ex.replicate(req.mode, progress=lambda f, s: progress(f, s), sections=req.sections, workers=req.workers)
        ex.save_results(r)
        return {"saved": True, "elapsed_s": r["elapsed_s"]}
    return {"job": start_job("replicate", fn)}


@app.get("/api/results")
def results():
    r = ex.load_results()
    return JSONResponse(clean(r) if r else {"empty": True, "paper": PAPER})


# ---------------------------------------------------------------------------
# Frontend
# ---------------------------------------------------------------------------

@app.get("/")
def index():
    return FileResponse(os.path.join(FRONT, "index.html"))


app.mount("/static", StaticFiles(directory=FRONT), name="static")


@app.on_event("startup")
def _warm():
    threading.Thread(target=get_model, daemon=True).start()
