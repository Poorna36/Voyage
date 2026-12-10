"""
tests/test_registration_engine.py
=================================
The registration engine must report measured values only.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.services import pair_generator
from api.services.registration import checkpoint_rmse, register


def _textured(seed: int = 3, size: int = 400) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(0, 255, (size, size)).astype(np.uint8), (0, 0), 2.0)
    for _ in range(40):
        c = tuple(int(v) for v in rng.integers(20, size - 20, 2))
        cv2.circle(img, c, int(rng.integers(4, 25)), int(rng.integers(0, 255)), -1)
    return img


def test_checkpoint_rmse_zero_for_identical_models():
    M = cv2.getRotationMatrix2D((100, 100), 7.0, 1.1)
    H = np.vstack([M, [0, 0, 1]])
    assert checkpoint_rmse(H, M, (200, 200)) == pytest.approx(0.0, abs=1e-9)


def test_register_recovers_known_warp():
    src = _textured()
    truth = pair_generator.simulated_warp_matrix(src.shape, rot_deg=4.0, scale=1.03, dx=6.0, dy=-4.0)
    ref = cv2.warpAffine(src, truth, (src.shape[1], src.shape[0]), borderMode=cv2.BORDER_REFLECT_101)

    res = register(src, ref, "sift", truth=truth)

    assert res.status == "registered"
    assert res.inlier_count >= 8
    assert res.gt_rmse_px is not None and res.gt_rmse_px < 0.5
    assert res.rotation_deg == pytest.approx(4.0, abs=0.1)
    assert res.scale_factor == pytest.approx(1.03, abs=0.01)
    assert res.ssim_after_warp is not None and res.ssim_after_warp > 0.8
    assert len(res.keypoints) == min(res.candidate_count, 300)
    assert all(kp["is_inlier"] in (True, False) for kp in res.keypoints)


def test_register_reports_failure_instead_of_inventing_matches():
    flat = np.full((200, 200), 128, np.uint8)
    res = register(flat, flat.copy(), "sift")
    assert res.status in ("insufficient_matches", "skipped")
    assert res.inlier_count == 0
    assert res.residual_rmse_px is None
    assert res.keypoints == []


@pytest.fixture()
def isolated_processed(tmp_path, monkeypatch):
    monkeypatch.setattr(pair_generator, "PROCESSED_DIR", tmp_path)
    return tmp_path


def test_generated_pair_records_truth_and_measured_metrics(isolated_processed):
    record = pair_generator.load_pair_record("tycho")
    assert record["schema_version"] == pair_generator.GT_SCHEMA_VERSION
    assert record["truth"]["source"] == "simulated"
    assert record["rmse_kind"] == "checkpoint_vs_truth"
    assert record["rmse_px"] < 1.0
    # Only matchers that actually ran appear in the benchmark table.
    assert list(record["matcher_benchmarks"]) == ["sift"]


def test_stale_fabricated_records_are_regenerated(isolated_processed):
    pair_generator.load_pair_record("tycho")
    gt = isolated_processed / "tycho" / "ground_truth.json"
    gt.write_text('{"rmse_px": 0.31, "matcher_winner": "lightglue"}')
    record = pair_generator.load_pair_record("tycho")
    assert record["schema_version"] == pair_generator.GT_SCHEMA_VERSION
    assert record["matcher_winner"] == "sift"


def test_pipeline_run_measures_and_records(isolated_processed):
    from api.server import app

    client = TestClient(app)
    res = client.post("/api/pipeline/run", json={"pair_id": "tycho", "matcher": "lnift"})
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "completed"
    m = body["metrics"]
    assert m["matcher"] == "lnift"
    assert m["inlier_count"] <= m["candidate_count"]
    assert m["gt_rmse_px"] is not None

    telemetry = client.get("/api/science/telemetry/tycho").json()
    assert set(telemetry["matcher_benchmarks"]) == {"sift", "lnift"}
    assert telemetry["matcher_winner"] in {"sift", "lnift"}

    history = client.get("/api/pipeline/history").json()
    assert any(run["run_id"] == body["run_id"] for run in history)


def test_pipeline_passes_pair_metadata_to_the_crater_gate(isolated_processed):
    """Regression: the crater matcher used to see density 0 and skip every pair."""
    from api.server import app

    client = TestClient(app)
    # Highland terrain with density above tau_c: the gate must pass.
    body = client.post("/api/pipeline/run", json={"pair_id": "manzinus", "matcher": "crater"}).json()
    reason = body["metrics"].get("reason") or ""
    assert "gate_skip" not in reason, reason
    # Mare terrain is gated off, and says why.
    body = client.post(
        "/api/pipeline/run", json={"pair_id": "synth_001_equatorial_mare_baseline", "matcher": "crater"}
    ).json()
    assert body["status"] == "skipped"
    assert "gate_skip" in body["metrics"]["reason"]


def test_crop_reports_measured_local_fit(isolated_processed):
    from api.server import app

    body = TestClient(app).get("/api/datasets/tycho/crop?norm_x=0.5&norm_y=0.5&crop_size=256&zoom=1").json()
    assert body["local_rmse_px"] is None or 0 <= body["local_rmse_px"] < 3.0
    kps = body["local_keypoints"]
    assert kps, "a textured crop should produce matches"
    assert all("residual_px" in k for k in kps)
    # Confidence is no longer floored at 0.7, and inliers come from a fit.
    assert all(0.0 <= k["confidence"] <= 1.0 for k in kps)


def test_telemetry_and_keypoints_describe_the_latest_run(isolated_processed):
    """Regression: runs never wrote back, so the 2D view kept generation-time SIFT matches."""
    from api.server import app

    client = TestClient(app)
    gen = client.get("/api/science/telemetry/tycho").json()
    run = client.post("/api/pipeline/run", json={"pair_id": "tycho", "matcher": "lnift"}).json()["metrics"]
    telemetry = client.get("/api/science/telemetry/tycho").json()
    assert telemetry["candidate_count"] == run["candidate_count"]
    assert telemetry["inlier_count"] == run["inlier_count"]
    assert telemetry["homography_matrix"] == run["homography_matrix"]
    assert run["candidate_count"] != gen["candidate_count"] or run["homography_matrix"] != gen["homography_matrix"]
    kps = client.get("/api/science/keypoints/tycho").json()
    assert len(kps) == min(run["candidate_count"], 300)
    outliers = run["candidate_count"] - run["inlier_count"]
    assert sum(not k["is_inlier"] for k in kps) == min(outliers, 90)


def test_keypoint_sample_includes_outliers():
    """A top-confidence cut used to return only inliers, so the viewer showed 0 outliers."""
    from api.services.registration import MAX_KEYPOINTS_RETURNED, _keypoint_sample

    rng = np.random.default_rng(0)
    conf = rng.random(900)
    inl = np.ones(900, bool)
    inl[rng.choice(900, 60, replace=False)] = False
    conf[inl] += 1.0  # every inlier outranks every outlier
    idx = _keypoint_sample(conf, inl)
    assert len(idx) == MAX_KEYPOINTS_RETURNED
    assert len(set(idx.tolist())) == len(idx)
    assert (~inl[idx]).sum() == 60  # all outliers fit within the 30% share
    assert np.all(np.diff(conf[idx]) <= 0)  # most confident first


def test_keypoint_sample_small_and_outlier_heavy_sets():
    from api.services.registration import _keypoint_sample

    conf = np.linspace(1, 0, 20)
    inl = np.zeros(20, bool)
    inl[:3] = True
    idx = _keypoint_sample(conf, inl)
    assert sorted(idx.tolist()) == list(range(20))  # fewer than the cap: everything
