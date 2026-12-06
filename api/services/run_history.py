"""
api/services/run_history.py
===========================
Pipeline run history that survives restarts.

Runs are appended to ``data/runs/history.jsonl`` (one JSON object per
line, gitignored) and the newest ``MAX_RUNS`` are kept in memory for fast
lookups. Appends take a process-wide lock and a file lock, so several
workers can write to the same file safely.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
HISTORY_PATH = PROJECT_ROOT / "data" / "runs" / "history.jsonl"
MAX_RUNS = 500

_lock = threading.Lock()
_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_loaded_from: Optional[Path] = None


def _flock(f, exclusive: bool) -> None:
    try:
        import fcntl

        fcntl.flock(f.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
    except (ImportError, OSError):  # Windows or unsupported filesystem
        pass


def _ensure_loaded() -> None:
    global _loaded_from
    if _loaded_from == HISTORY_PATH:
        return
    _cache.clear()
    if HISTORY_PATH.exists():
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            _flock(f, exclusive=False)
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    run = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("Skipping malformed run history line %d", lineno)
                    continue
                _cache[run["run_id"]] = run
                while len(_cache) > MAX_RUNS:
                    _cache.popitem(last=False)
    _loaded_from = HISTORY_PATH


def record(run: Dict[str, Any]) -> None:
    """Append a run to the history file and the in-memory cache."""
    line = json.dumps(run, default=str)
    with _lock:
        _ensure_loaded()
        HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(HISTORY_PATH, "a", encoding="utf-8") as f:
            _flock(f, exclusive=True)
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        _cache[run["run_id"]] = run
        while len(_cache) > MAX_RUNS:
            _cache.popitem(last=False)


def get(run_id: str) -> Optional[Dict[str, Any]]:
    with _lock:
        _ensure_loaded()
        return _cache.get(run_id)


def recent(limit: int = 100, pair_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Newest first, optionally for one pair."""
    with _lock:
        _ensure_loaded()
        runs = list(reversed(_cache.values()))
    if pair_id:
        runs = [r for r in runs if r.get("pair_id") == pair_id]
    return runs[:limit]
