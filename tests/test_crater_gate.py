"""
tests/test_crater_gate.py
=========================
The crater matcher's gate must see the pair's real density and terrain.
"""
from __future__ import annotations

import numpy as np
import pytest

from api.services import registration
from api.services.registration import pair_match_kwargs, register
from src.matching.crater import CraterMatcher

ALLOWED = {"highland", "polar_highland", "polar"}


@pytest.mark.parametrize(
    "terrain,expected",
    [
        ("highland", True),
        ("polar_highland", True),
        ("polar", True),
        ("equatorial_highland", True),
        ("midlatitude_highland", True),
        ("equatorial_mare", False),
        ("polar_mare", False),
        ("crater_floor", False),
        ("unknown", False),
        (None, False),
        ("", False),
    ],
)
def test_terrain_families(terrain, expected):
    assert CraterMatcher.terrain_allowed(terrain, ALLOWED) is expected


def test_gate_uses_density_and_terrain():
    gate = CraterMatcher.check_gate
    assert gate(5.0, 5.0, "polar_highland", "polar_highland", 3.0, ALLOWED)[0]
    ok, reason = gate(2.0, 5.0, "polar_highland", "polar_highland", 3.0, ALLOWED)
    assert not ok and "src_density" in reason
    ok, reason = gate(5.0, 5.0, "equatorial_mare", "equatorial_mare", 3.0, ALLOWED)
    assert not ok and "terrain_src" in reason


def test_unknown_density_leaves_the_gate_to_the_detector():
    assert CraterMatcher.check_gate(None, None, "highland", "highland", 3.0, ALLOWED)[0]


def test_pair_match_kwargs_reads_the_manifest_entry():
    pair = {
        "crater_density_per_km2": 6.2,
        "terrain_class": "equatorial_highland",
        "src": {"gsd_m": 0.25},
        "ref": {"gsd_m": 0.5},
    }
    kw = pair_match_kwargs(pair, "crater")
    assert kw["crater_density_src"] == 6.2 and kw["crater_density_ref"] == 6.2
    assert kw["terrain_src"] == "equatorial_highland"
    assert kw["gsd_ratio"] == pytest.approx(0.5)
    # Other matchers take no per-pair inputs.
    assert pair_match_kwargs(pair, "sift") == {}


def test_pair_match_kwargs_handles_missing_metadata():
    kw = pair_match_kwargs({"src": {}, "ref": {}, "crater_density_per_km2": None}, "crater")
    assert kw["crater_density_src"] is None
    assert kw["terrain_src"] == "unknown"
    assert "gsd_ratio" not in kw


def test_rejected_model_reports_no_model_metrics(monkeypatch):
    """Fewer inliers than needed: the fitted model and its numbers are discarded."""
    from src.matching.base import MatchResult

    rng = np.random.default_rng(0)
    src_xy = rng.uniform(0, 200, (12, 2)).astype(np.float32)
    ref_xy = rng.uniform(0, 200, (12, 2)).astype(np.float32)  # unrelated: few inliers

    class Junk:
        def match(self, src, ref, **kw):
            return MatchResult(
                src_xy=src_xy, ref_xy=ref_xy,
                confidence=np.ones(12, np.float32), scale=np.ones(12, np.float32),
            )

    monkeypatch.setattr(registration, "get_matcher", lambda _id: Junk())
    img = np.zeros((200, 200), np.uint8)
    res = register(img, img, "sift", truth=np.eye(3)[:2])
    assert res.inlier_count < registration.MIN_MATCHES_FOR_MODEL
    assert res.status == "insufficient_matches"
    assert res.gt_rmse_px is None and res.residual_rmse_px is None
    assert res.homography_matrix is None and res.rotation_deg is None
