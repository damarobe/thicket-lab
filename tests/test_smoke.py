"""Fast smoke tests for every pipeline stage and the REST API (run in CI)."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
sys.path.insert(0, ROOT)

from thicket.forest import SceneConfig, SensorModel, VoxelMap, generate_scene, detect, carve, UNKNOWN, FREE  # noqa: E402
from thicket.posterior import get_model, CompletionEnsemble, make_training_set  # noqa: E402
from thicket import experiments as ex  # noqa: E402
from thicket import navigation as nav  # noqa: E402
from thicket.localization import localization_run  # noqa: E402


@pytest.fixture(scope="module")
def scene():
    return generate_scene(SceneConfig(seed=3))


@pytest.fixture(scope="module")
def ens():
    return get_model()


def test_scene_generation(scene):
    s = scene.summary()
    assert s["n_trunks"] > 5 and s["n_edges"] > 20 and s["n_points"] > 1000
    assert np.all(scene.pt_r > 0)
    # start and goal are kept clear of branches
    assert np.min(np.linalg.norm(scene.pts - scene.start, axis=1)) > 0.9


def test_detection_and_carving(scene):
    rng = np.random.default_rng(0)
    sensor = SensorModel()
    det, obs, state = detect(scene, scene.start, 0.0, sensor, rng)
    assert len(det) == len(obs) and len(det) > 0
    assert set(np.unique(state)).issubset({0, 1, 2, 3})
    vm = VoxelMap(scene.cfg)
    carve(vm, scene, scene.start, scene.start, 0.0, sensor, rng)
    assert (vm.state == FREE).sum() > 100 and (vm.state == UNKNOWN).sum() > 100


def test_completion_model_shapes(ens):
    X, Y = make_training_set(n_scenes=1, seed=5)
    pi, mu, sd = ens.mixture(X[:8])
    assert pi.shape == (8, ens.E, ens.K)
    assert np.allclose(pi.sum(-1), 1.0, atol=1e-5)
    samples = ens.sample_y(X[:8], 4, np.random.default_rng(0))
    assert samples.shape == (8, 4, 3)


def test_posterior_and_metrics(scene, ens):
    R = ex.perceive(scene, ex.P_METHODS["thicket"], seed=1, ens=ens)
    post = R["post"]
    assert post.M == 16
    p = post.p_occ(post.obs_pts[:50])
    assert np.all(p == 1.0)
    m = ex.perception_metrics(scene, ex.P_METHODS["thicket"], R)
    assert m is not None and 0.0 <= m["mIoU"] <= 1.0


def test_localization_runs(scene):
    out = localization_run(scene, seed=0, steps=30, blackout=(10, 14))
    assert set(out["methods"]) == {"dead_reckoning", "trunk_naive", "thicket", "lio"}
    for v in out["methods"].values():
        assert np.isfinite(v["metrics"]["ATE_rmse_m"])


@pytest.mark.parametrize("method", ["sevae", "thicket"])
def test_episode_runs(ens, method):
    o = nav.run_episode(nav.scene_for(7001), nav.method_cfg(method), ens, seed=1, max_steps=6, record=True)
    assert o["steps"] >= 1 and len(o["frames"]) == o["steps"]
    assert o["frames"][0]["mode"] in {"goal", "sense", "hover", "brake", "retreat"}


def test_api_status_and_scene():
    from fastapi.testclient import TestClient
    from backend.main import app
    c = TestClient(app)
    r = c.get("/api/status")
    assert r.status_code == 200 and "methods" in r.json()
    r = c.post("/api/scene", json={"seed": 5, "n_views": 2, "M": 4})
    assert r.status_code == 200
    d = r.json()
    assert d["counts"]["observed"] > 0 and "slice" in d
    r = c.post("/api/active", json={"id": d["id"]})
    a = r.json()
    # with no collision-relevant ambiguity in the corridor there is nothing to score
    assert r.status_code == 200 and "H_corridor" in a and len(a["scored"]) in (0, 7)
    assert c.get("/").status_code == 200
    assert c.get("/static/vendor/plotly.min.js").status_code == 200
