"""
tests/test_run_history.py
=========================
Pipeline runs are persisted and survive a restart.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.services import pair_generator, run_history


@pytest.fixture()
def history_file(tmp_path, monkeypatch):
    path = tmp_path / "runs" / "history.jsonl"
    monkeypatch.setattr(run_history, "HISTORY_PATH", path)
    monkeypatch.setattr(run_history, "_loaded_from", None)
    monkeypatch.setattr(pair_generator, "PROCESSED_DIR", tmp_path / "processed")
    return path


def _simulate_restart(monkeypatch):
    run_history._cache.clear()
    monkeypatch.setattr(run_history, "_loaded_from", None)


def test_record_and_reload(history_file, monkeypatch):
    for i in range(3):
        run_history.record({"run_id": f"r{i}", "pair_id": "tycho" if i < 2 else "plato"})
    assert history_file.read_text().count("\n") == 3
    _simulate_restart(monkeypatch)
    assert [r["run_id"] for r in run_history.recent()] == ["r2", "r1", "r0"]
    assert [r["run_id"] for r in run_history.recent(pair_id="tycho")] == ["r1", "r0"]
    assert run_history.get("r0") == {"run_id": "r0", "pair_id": "tycho"}


def test_malformed_lines_are_skipped(history_file, monkeypatch):
    history_file.parent.mkdir(parents=True)
    history_file.write_text('{"run_id": "ok", "pair_id": "x"}\nnot json\n\n')
    _simulate_restart(monkeypatch)
    assert [r["run_id"] for r in run_history.recent()] == ["ok"]


def test_cache_is_bounded(history_file, monkeypatch):
    monkeypatch.setattr(run_history, "MAX_RUNS", 5)
    for i in range(8):
        run_history.record({"run_id": f"r{i}", "pair_id": "p"})
    _simulate_restart(monkeypatch)
    assert [r["run_id"] for r in run_history.recent()] == ["r7", "r6", "r5", "r4", "r3"]


def test_api_history_survives_restart(history_file, monkeypatch):
    from api.server import app

    client = TestClient(app)
    run = client.post("/api/pipeline/run", json={"pair_id": "tycho", "matcher": "sift"}).json()
    _simulate_restart(monkeypatch)
    assert client.get(f"/api/pipeline/status/{run['run_id']}").json()["run_id"] == run["run_id"]
    history = client.get("/api/pipeline/history?pair_id=tycho&limit=5").json()
    assert history[0]["run_id"] == run["run_id"]
    assert client.get("/api/pipeline/status/does-not-exist").status_code == 404
