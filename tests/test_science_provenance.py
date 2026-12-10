"""
tests/test_science_provenance.py
================================
Targets resolve to their own data, unknown targets are 404, nothing is
synthesised for arbitrary names, and modelled science data says so.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.pairs import resolve_pair_id
from api.server import app
from api.services import pair_generator


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(pair_generator, "PROCESSED_DIR", tmp_path)
    return TestClient(app)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("haworth", "haworth"),            # used to resolve to Boguslawsky's pair
        ("Shackleton", "shackleton"),
        ("boguslawsky-site", "boguslawsky"),
        ("shackleton-rim", "shackleton"),
        ("synth_002_equatorial_highland_rot15", "synth_002_equatorial_highland_rot15"),
        ("atlantis", None),
        ("xyz-site", None),
    ],
)
def test_resolution(client, raw, expected):
    assert resolve_pair_id(raw) == expected


@pytest.mark.parametrize(
    "url",
    [
        "/api/science/telemetry/atlantis",
        "/api/science/keypoints/atlantis",
        "/api/science/slz/atlantis",
        "/api/science/spectral/atlantis",
        "/api/science/craters/atlantis",
        "/api/datasets/atlantis/image/src",
        "/api/datasets/atlantis/crop",
    ],
)
def test_unknown_targets_are_404(client, url):
    assert client.get(url).status_code == 404


def test_pipeline_run_unknown_target_is_404(client):
    res = client.post("/api/pipeline/run", json={"pair_id": "atlantis", "matcher": "sift"})
    assert res.status_code == 404


def test_crater_search_does_not_invent_craters(client):
    assert client.get("/api/science/craters/?q=atlantis").json() == []
    names = [c["id"] for c in client.get("/api/science/craters/?q=shackleton").json()]
    assert names == ["shackleton"]


def test_modelled_science_is_labelled(client):
    spectral = client.get("/api/science/spectral/shackleton").json()
    assert spectral["source"] == "modelled_from_catalog"
    assert spectral["pair_id"] == "shackleton"

    curated = client.get("/api/science/slz/boguslawsky").json()
    assert curated["source"] == "curated_reference"

    heuristic = client.get("/api/science/slz/haworth").json()
    assert heuristic["source"] == "catalog_slope_heuristic"
    assert heuristic["optimal_landing_site"]["elevation_m"] is None


def test_distinct_targets_get_distinct_pairs(client):
    a = client.get("/api/science/telemetry/haworth").json()
    b = client.get("/api/science/telemetry/boguslawsky").json()
    assert a["pair_id"] == "haworth" and b["pair_id"] == "boguslawsky"
