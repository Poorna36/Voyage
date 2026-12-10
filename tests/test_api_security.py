"""
tests/test_api_security.py
==========================
Regression tests for API input validation and access control.
"""
from __future__ import annotations

import io
import zipfile

import pytest
from fastapi.testclient import TestClient

from api import security
from api.server import app
from api.settings import get_settings


@pytest.fixture()
def client():
    return TestClient(app)


@pytest.fixture()
def settings_env(monkeypatch):
    """Set environment variables and rebuild the cached settings."""

    def _apply(**env):
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        get_settings.cache_clear()

    yield _apply
    get_settings.cache_clear()


def test_health(client):
    assert client.get("/api/health").json()["status"] == "online"


@pytest.mark.parametrize(
    "bad_id",
    ["..%2F..%2Fetc", "a..b", "%2E%2E", "a%5Cb", "-leading-dash", "x" * 129],
)
def test_path_ids_reject_traversal(client, bad_id):
    for url in (
        f"/api/science/slz/{bad_id}",
        f"/api/science/telemetry/{bad_id}",
        f"/api/datasets/{bad_id}/crop",
        f"/api/metrics/{bad_id}",
    ):
        res = client.get(url)
        assert res.status_code in (404, 422), (url, res.status_code)


@pytest.mark.parametrize("good_id", ["shackleton", "boguslawsky-site", "Shackleton Crater", "custom_mission_1"])
def test_id_pattern_accepts_real_names(good_id):
    import re

    assert re.match(security.ID_PATTERN, good_id)


def test_crop_rejects_out_of_range_params(client):
    assert client.get("/api/datasets/tycho/crop?crop_size=100000").status_code == 422
    assert client.get("/api/datasets/tycho/crop?norm_x=5").status_code == 422
    assert client.get("/api/datasets/tycho/crop?zoom=0").status_code == 422


def test_cors_does_not_reflect_arbitrary_origins(client):
    res = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in res.headers
    res = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert res.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_config_write_disabled_without_key(client, settings_env):
    settings_env(VOYAGE_API_KEY="")
    res = client.post("/api/config/matcher-params", json={"sift": {"lowe_ratio": 0.8}})
    assert res.status_code == 403


def test_raw_yaml_overwrite_endpoint_is_gone(client):
    assert client.post("/api/config/matchers", json={"sift": {}}).status_code == 405


def test_config_write_requires_matching_key(client, settings_env, tmp_path, monkeypatch):
    from api.services import matcher_config

    monkeypatch.setattr(matcher_config, "OVERRIDES_PATH", tmp_path / "matchers.local.yaml")
    settings_env(VOYAGE_API_KEY="s3cret")
    body = {"sift": {"lowe_ratio": 0.8}}
    assert client.post("/api/config/matcher-params", json=body).status_code == 401
    wrong = client.post("/api/config/matcher-params", json=body, headers={"X-API-Key": "nope"})
    assert wrong.status_code == 401
    res = client.post("/api/config/matcher-params", json=body, headers={"X-API-Key": "s3cret"})
    assert res.status_code == 200
    assert res.json()["values"]["sift"]["lowe_ratio"] == 0.8


def test_pipeline_run_rejects_unknown_matcher(client):
    res = client.post("/api/pipeline/run", json={"pair_id": "tycho", "matcher": "rm -rf"})
    assert res.status_code == 422
    res = client.post("/api/pipeline/run", json={"pair_id": "../../etc", "matcher": "sift"})
    assert res.status_code == 422


def _zip_bytes(entries):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_safe_extract_blocks_zip_slip(tmp_path):
    archive = tmp_path / "evil.zip"
    archive.write_bytes(_zip_bytes({"../../escaped.txt": "x"}))
    with pytest.raises(security.UnsafeArchiveError):
        security.safe_extract_zip(archive, tmp_path / "out", max_members=10, max_total_bytes=1 << 20)
    assert not (tmp_path / "escaped.txt").exists()


def test_safe_extract_blocks_oversized_archives(tmp_path):
    archive = tmp_path / "big.zip"
    archive.write_bytes(_zip_bytes({"a.bin": b"\0" * 4096}))
    with pytest.raises(security.UnsafeArchiveError):
        security.safe_extract_zip(archive, tmp_path / "out", max_members=10, max_total_bytes=1024)
    archive.write_bytes(_zip_bytes({f"f{i}.txt": "x" for i in range(5)}))
    with pytest.raises(security.UnsafeArchiveError):
        security.safe_extract_zip(archive, tmp_path / "out", max_members=3, max_total_bytes=1 << 20)


def test_upload_size_limit(client, settings_env, tmp_path, monkeypatch):
    from api.services import pair_generator

    monkeypatch.setattr(pair_generator, "PROCESSED_DIR", tmp_path / "data" / "processed")
    settings_env(VOYAGE_MAX_UPLOAD_MB="1")
    payload = b"\0" * (1024 * 1024 + 10)
    res = client.post(
        "/api/datasets/upload",
        files={"files": ("big.img", payload, "application/octet-stream")},
    )
    assert res.status_code == 413
    processed = tmp_path / "data" / "processed"
    assert not processed.exists() or not any(processed.iterdir())


def test_ratio_test_handles_single_neighbour():
    class M:
        def __init__(self, d):
            self.distance = d

    good = security.ratio_test([[M(1.0)], [M(1.0), M(10.0)], [M(9.0), M(10.0)]], 0.75)
    assert len(good) == 1
