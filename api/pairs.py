"""
api/pairs.py
============
One resolver from a requested ID to the pair whose data is served.

A request resolves to

1. an existing folder in data/processed (generated or uploaded pairs),
2. a pair in the manifest (curated or uploaded),
3. a crater in the science catalog (its pair is generated from the
   crater's own imagery on first use), or
4. one of those with a UI suffix, e.g. "boguslawsky-site" -> "boguslawsky".

Anything else is unknown and the API answers 404. Requests used to fall
through to a fixed synthetic pair, so every unknown name (and several
real craters) showed another target's data.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Set

from fastapi import HTTPException

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _processed_dir() -> Path:
    from api.services import pair_generator

    return pair_generator.PROCESSED_DIR


def known_ids() -> Set[str]:
    from api.manifest import load_pairs
    from api.routes.science import CRATER_CATALOG

    ids = {str(p.get("pair_id", "")).lower() for p in load_pairs()}
    ids |= {c["id"].lower() for c in CRATER_CATALOG}
    processed = _processed_dir()
    if processed.is_dir():
        ids |= {d.name.lower() for d in processed.iterdir() if d.is_dir()}
    ids.discard("")
    return ids


def resolve_pair_id(raw: str) -> Optional[str]:
    """The pair ID to serve for ``raw``, or None when nothing matches."""
    pid = raw.strip().lower()
    if not pid:
        return None
    ids = known_ids()
    if pid in ids:
        return pid
    for candidate in sorted(ids, key=len, reverse=True):
        if pid.startswith(candidate + "-") or pid.startswith(candidate + "_"):
            return candidate
    return None


def require_pair_id(raw: str) -> str:
    """Like ``resolve_pair_id`` but raises HTTP 404 for unknown IDs."""
    resolved = resolve_pair_id(raw)
    if resolved is None:
        raise HTTPException(status_code=404, detail=f"Unknown pair or target '{raw}'")
    return resolved
