"""
tests/test_upload_metadata.py
=============================
An upload without a PDS-4 footprint must not get invented coordinates,
sun angles, acquisition time or overlap, and must still be listed.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import manifest
from api.routes import datasets
from api.server import app
from api.services import pair_generator

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_images" / "img1_highlands.jpg"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(pair_generator, "PROCESSED_DIR", tmp_path / "data" / "processed")
    monkeypatch.setattr(manifest, "UPLOADS_PATH", tmp_path / "uploads.jsonl")
    return TestClient(app)


def test_upload_without_footprint_reports_unknowns(client):
    with open(SAMPLE, "rb") as f:
        res = client.post(
            "/api/datasets/upload",
            files={"files": ("img1_highlands.jpg", f, "image/jpeg")},
            data={"pair_name": "no footprint"},
        )
    assert res.status_code == 200, res.text
    body = res.json()
    pair = body["pair"]
    assert pair["latitude_center_deg"] is None
    assert pair["longitude_center_deg"] is None
    assert pair["location_known"] is False
    assert pair["terrain_class"] is None
    assert pair["overlap_fraction"] is None
    assert pair["src"]["solar_incidence_deg"] is None
    assert pair["src"]["utc"] is None
    assert pair["src"]["gsd_source"] == "nominal_for_sensor"
    site = body["metrics"]["slz"]["optimal_landing_site"]
    assert site == {"lat": None, "lon": None, "elevation_m": None, "hazard_probability": site["hazard_probability"]}

    listed = [p["pair_id"] for p in client.get("/api/datasets/").json()]
    assert body["pair_id"] in listed
