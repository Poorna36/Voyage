"""
api/manifest.py
===============
One place to read the pair manifest.

``data/pairs/manifest.jsonl`` is the curated, version-controlled list of
benchmark pairs. Pairs created through ``POST /api/datasets/upload`` are
runtime data and go to ``data/pairs/uploads.jsonl`` instead (gitignored),
so uploads never change a tracked file or leak into the train/test splits
that the leakage audit checks.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "pairs" / "manifest.jsonl"
UPLOADS_PATH = PROJECT_ROOT / "data" / "pairs" / "uploads.jsonl"

_write_lock = threading.Lock()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read a JSONL file, skipping blank and malformed lines."""
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("Skipping malformed line %d in %s", lineno, path)
    return rows


def load_pairs(include_uploads: bool = True) -> List[Dict[str, Any]]:
    """Curated pairs, followed by uploaded pairs when ``include_uploads``."""
    pairs = read_jsonl(MANIFEST_PATH)
    if include_uploads:
        pairs.extend(read_jsonl(UPLOADS_PATH))
    return pairs


def find_pair(pair_id: str, pairs: Iterable[Dict[str, Any]] | None = None) -> Dict[str, Any] | None:
    """Case-insensitive lookup by ``pair_id``."""
    wanted = pair_id.strip().lower()
    for pair in pairs if pairs is not None else load_pairs():
        if str(pair.get("pair_id", "")).lower() == wanted:
            return pair
    return None


def append_upload(record: Dict[str, Any]) -> None:
    """Record an uploaded pair in the runtime uploads manifest."""
    UPLOADS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _write_lock, open(UPLOADS_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
