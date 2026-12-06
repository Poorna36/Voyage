"""Shared pytest fixtures."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_run_history(tmp_path, monkeypatch):
    """Keep pipeline runs made by tests out of the real data/runs/history.jsonl."""
    from api.services import run_history

    monkeypatch.setattr(run_history, "HISTORY_PATH", tmp_path / "_runs" / "history.jsonl")
    monkeypatch.setattr(run_history, "_loaded_from", None)
    run_history._cache.clear()
