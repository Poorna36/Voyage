"""
tests/test_msm_routing.py
=========================
matcher="auto": the MSM routes the run and the decision is reported.
"""
from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.services import msm_routing, pair_generator


@pytest.fixture()
def isolated_processed(tmp_path, monkeypatch):
    monkeypatch.setattr(pair_generator, "PROCESSED_DIR", tmp_path)
    return tmp_path


def test_image_statistics_are_measured():
    flat = np.full((64, 64), 100, np.uint8)
    rng = np.random.default_rng(0)
    noisy = rng.integers(0, 255, (64, 64)).astype(np.uint8)
    stats_flat = msm_routing.image_statistics(flat, flat)
    stats_noisy = msm_routing.image_statistics(noisy, noisy)
    assert stats_flat["src_texture_contrast"] == pytest.approx(0.0, abs=1e-3)
    assert stats_noisy["src_texture_contrast"] > 20
    assert stats_noisy["src_mean_gradient"] > stats_flat["src_mean_gradient"]


def test_selector_loads_regardless_of_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(msm_routing, "_selector", None)
    assert msm_routing.get_selector().is_loaded


def test_auto_run_reports_msm_decision(isolated_processed):
    from api.server import app

    body = TestClient(app).post("/api/pipeline/run", json={"pair_id": "tycho", "matcher": "auto"}).json()
    m = body["metrics"]
    assert m["requested_matcher"] == "auto"
    decision = m["msm"]
    assert decision["matchers_run"]
    assert body["matcher"] == decision["chosen_after_measurement"]
    assert body["matcher"] in decision["matchers_run"]
    assert set(decision["all_probs"]) >= {"sift", "rift2", "lightglue", "crater"}


def test_auto_falls_back_to_sift_when_model_missing(isolated_processed, monkeypatch):
    class Unloaded:
        is_loaded = False
        model_path = "missing.pkl"

    monkeypatch.setattr(msm_routing, "get_selector", lambda: Unloaded())
    record = pair_generator.load_pair_record("tycho")
    src = np.asarray(__import__("cv2").imread(str(isolated_processed / "tycho" / "src.jpg"), 0))
    ref = np.asarray(__import__("cv2").imread(str(isolated_processed / "tycho" / "ref.jpg"), 0))
    best, results, decision = msm_routing.route_and_register({"pair_id": "tycho"}, src, ref, None)
    assert best.matcher == "sift"
    assert decision["routing_reason"].startswith("msm_unavailable")
    assert record["schema_version"] == pair_generator.GT_SCHEMA_VERSION
