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
from typing import Any, Dict, Optional, Set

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


def pair_metadata(pair_id: str) -> Optional[Dict[str, Any]]:
    """Metadata for a resolved pair, from one place.

    1. The manifest entry (curated pairs and uploads) describes the images
       that are actually processed, so it wins.
    2. A catalog crater without a manifest pair: location and illumination
       from the catalog. Its imagery is generated, so its pixel scale is not
       known and ``gsd_m`` is ``None``.
    3. A processed folder with neither: nothing is known beyond the ID.

    There used to be a third table of "presets" in the pipeline route that
    shadowed the manifest with different GSD, sun angle and crater density
    for the same pairs, so the header, the Findings page and the engine
    each showed different numbers.
    """
    from api.manifest import find_pair
    from api.routes.science import CRATER_CATALOG

    clean_id = pair_id.strip().lower()
    pair = find_pair(clean_id)
    if pair is not None:
        return pair

    for c in CRATER_CATALOG:
        if c["id"] == clean_id:
            region = str(c.get("region", "")).lower()
            polar = abs(c["lat"]) > 65
            terrain = "polar_highland" if polar else ("highland" if "highland" in region else None)
            return {
                "pair_id": c["id"],
                "name": c["name"],
                "src": {
                    "sensor": "OHRC",
                    "gsd_m": None,
                    "solar_incidence_deg": c.get("solar_incidence_deg"),
                    "solar_azimuth_deg": c.get("solar_azimuth_deg"),
                },
                "ref": {"type": "LRO_NAC", "gsd_m": None},
                "terrain_class": terrain,
                "latitude_center_deg": c["lat"],
                "longitude_center_deg": c["lon"],
                "imagery": "generated",
            }

    if (_processed_dir() / clean_id).is_dir():
        return {"pair_id": clean_id, "name": clean_id.replace("_", " ").title(), "src": {}, "ref": {}}
    return None


def pair_gsd_m(pair: Optional[Dict[str, Any]]) -> Optional[float]:
    """Source pixel scale in metres, or None when it is not known."""
    if not pair:
        return None
    value = (pair.get("src") or {}).get("gsd_m")
    try:
        return float(value) if value else None
    except (TypeError, ValueError):
        return None
