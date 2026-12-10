"""
backend/api/routes/config.py
-----------------------------
Exposes pipeline configuration (matchers, processing options, sensor configs)
to the frontend dashboard for display and parameter tuning.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import yaml
from fastapi import APIRouter, Depends, HTTPException

from api.security import PairId, require_api_key
from api.services import matcher_config

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/config", tags=["config"])

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"


def _load_yaml(name: str) -> Dict[str, Any]:
    """Load a YAML config file from the configs directory."""
    path = CONFIGS_DIR / name
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Config '{name}' not found")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@router.get("/")
async def list_configs():
    """List all available configuration files."""
    if not CONFIGS_DIR.exists():
        return {"configs": []}
    configs = [f.name for f in CONFIGS_DIR.glob("*.yaml")]
    return {"configs": sorted(configs)}


@router.get("/matchers")
async def get_matchers_config():
    """Return the matcher registry configuration (matchers.yaml)."""
    return _load_yaml("matchers.yaml")


@router.get("/matcher-params")
async def get_matcher_params():
    """Tunable matcher parameters (what the Engine panel edits) with their bounds."""
    return matcher_config.get_params()


@router.post("/matcher-params", dependencies=[Depends(require_api_key)])
async def update_matcher_params(updates: Dict[str, Dict[str, Any]]):
    """Update tunable parameters. Requires ``X-API-Key``.

    Values are validated against their bounds and stored in
    configs/matchers.local.yaml; matchers.yaml is never rewritten. The next
    pipeline run uses the new values.
    """
    try:
        return matcher_config.update_params(updates)
    except matcher_config.ConfigValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.post("/matcher-params/reset", dependencies=[Depends(require_api_key)])
async def reset_matcher_params():
    """Discard dashboard overrides and return to configs/matchers.yaml."""
    return matcher_config.reset_params()


@router.get("/default")
async def get_default_config():
    """Return global default configuration (default.yaml)."""
    return _load_yaml("default.yaml")


@router.get("/sensor/{sensor_name}")
async def get_sensor_config(sensor_name: PairId):
    """Return sensor-specific configuration.

    Valid sensor names: ohrc_nac, iirs_wac, tmc_wac, msm
    """
    filename = f"{sensor_name}.yaml"
    return _load_yaml(filename)


@router.get("/all")
async def get_all_configs():
    """Return all config files merged into a single response."""
    if not CONFIGS_DIR.exists():
        return {}
    result = {}
    for path in sorted(CONFIGS_DIR.glob("*.yaml")):
        key = path.stem  # e.g. "matchers", "default", "ohrc_nac"
        try:
            with open(path, "r", encoding="utf-8") as f:
                result[key] = yaml.safe_load(f) or {}
        except Exception as e:
            logger.warning("Failed to load config %s: %s", path.name, e)
            result[key] = {"error": str(e)}
    return result
