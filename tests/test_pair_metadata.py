"""
tests/test_pair_metadata.py
===========================
Every endpoint must describe a pair with the same metadata.

The pipeline route used to carry its own table of "presets" that shadowed
the manifest with different GSD, sun angle and crater density, so the
dashboard header, the Findings page and the engine disagreed.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.manifest import find_pair
from api.pairs import pair_gsd_m, pair_metadata
from api.services import pair_generator


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(pair_generator, "PROCESSED_DIR", tmp_path)
    from api.server import app

    return TestClient(app)


@pytest.mark.parametrize("pair_id", ["boguslawsky", "manzinus", "shackleton", "tycho", "clavius"])
def test_manifest_wins_everywhere(client, pair_id):
    manifest = find_pair(pair_id)
    assert manifest is not None
    assert pair_metadata(pair_id) == manifest

    details = client.get(f"/api/datasets/{pair_id}").json()
    assert details["src"]["gsd_m"] == manifest["src"]["gsd_m"]
    assert details["crater_density_per_km2"] == manifest["crater_density_per_km2"]

    telemetry = client.get(f"/api/science/telemetry/{pair_id}").json()
    assert telemetry["solar_incidence_deg"] == manifest["src"]["solar_incidence_deg"]
    assert telemetry["solar_azimuth_deg"] == manifest["src"]["solar_azimuth_deg"]
    if telemetry["translation_dx_px"] is not None:
        expected = round(telemetry["translation_dx_px"] * manifest["src"]["gsd_m"], 2)
        assert telemetry["translation_dx_m"] == pytest.approx(expected, abs=0.011)


def test_catalog_only_target_has_unknown_pixel_scale(client):
    meta = pair_metadata("faustini")
    assert meta is not None and meta["imagery"] == "generated"
    assert pair_gsd_m(meta) is None
    telemetry = client.get("/api/science/telemetry/faustini").json()
    assert telemetry["translation_dx_m"] is None
    crop = client.get("/api/datasets/faustini/crop", params={"norm_x": 0.5, "norm_y": 0.5}).json()
    assert crop["effective_gsd_m"] is None


def test_suffixed_ids_resolve_and_unknown_ids_404(client):
    assert client.get("/api/datasets/boguslawsky-site").json()["pair_id"] == "boguslawsky"
    assert client.get("/api/datasets/not_a_real_place").status_code == 404
