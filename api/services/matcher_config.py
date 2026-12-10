"""
api/services/matcher_config.py
==============================
The bridge between ``configs/matchers.yaml`` and the matcher classes.

``configs/matchers.yaml`` holds the reviewed defaults (with their
research notes) and is never rewritten. Edits from the dashboard go to
``configs/matchers.local.yaml`` (gitignored), which is merged on top.
This module

- exposes a small set of *tunable* parameters (what the dashboard's
  Engine panel edits) with types and bounds,
- writes edits to the overrides file only,
- turns the YAML into the constructor arguments each matcher expects.
"""
from __future__ import annotations

import copy
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "matchers.yaml"
OVERRIDES_PATH = PROJECT_ROOT / "configs" / "matchers.local.yaml"
MODELS_DIR = PROJECT_ROOT / "models"

_lock = threading.Lock()


@dataclass(frozen=True)
class Tunable:
    matcher: str
    name: str
    yaml_path: Tuple[str, ...]  # path inside matchers.yaml
    kind: type
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    default: Any = None
    label: str = ""


TUNABLES: List[Tunable] = [
    Tunable("sift", "lowe_ratio", ("sift", "lowe_ratio"), float, 0.5, 0.95, 0.75, "Lowe ratio"),
    Tunable("sift", "keypoint_budget", ("sift", "anms", "budget"), int, 200, 8000, 2000, "ANMS keypoint budget"),
    Tunable("rift2", "num_scales", ("rift2", "num_scales"), int, 2, 8, 4, "Log-Gabor scales"),
    Tunable("rift2", "num_orientations", ("rift2", "num_orientations"), int, 4, 12, 6, "Log-Gabor orientations"),
    Tunable("rift2", "keypoint_budget", ("rift2", "anms", "budget"), int, 200, 8000, 1500, "ANMS keypoint budget"),
    Tunable("lnift", "keypoint_budget", ("lnift", "anms", "budget"), int, 200, 8000, 1500, "ANMS keypoint budget"),
    Tunable("lightglue", "max_keypoints", ("lightglue", "max_keypoints"), int, 256, 8192, 2048, "SuperPoint max keypoints"),
    Tunable("crater", "density_gate", ("crater", "crater_density_gate"), float, 0.0, 50.0, 3.0, "Crater density gate (per km²)"),
    Tunable("crater", "min_crater_diameter_px", ("crater", "min_crater_diameter_px"), int, 4, 200, 8, "Min crater diameter (px)"),
    Tunable("crater", "yolo_weights", ("crater", "yolo_weights"), str, None, None, None, "YOLO weights"),
]


class ConfigValidationError(ValueError):
    pass


def _load(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_yaml() -> Dict[str, Any]:
    """Effective config: matchers.yaml with matchers.local.yaml on top."""
    return _merge(_load(CONFIG_PATH), _load(OVERRIDES_PATH))


def _get(d: Dict[str, Any], path: Tuple[str, ...]) -> Any:
    for key in path:
        if not isinstance(d, dict) or key not in d:
            return None
        d = d[key]
    return d


def _set(d: Dict[str, Any], path: Tuple[str, ...], value: Any) -> None:
    for key in path[:-1]:
        d = d.setdefault(key, {})
    d[path[-1]] = value


def available_crater_weights() -> List[str]:
    """Weight files actually present in models/, relative to the project root."""
    if not MODELS_DIR.is_dir():
        return []
    return sorted(str(p.relative_to(PROJECT_ROOT)) for p in MODELS_DIR.glob("*.pt"))


def reset_params() -> Dict[str, Any]:
    """Drop all dashboard overrides and return to matchers.yaml."""
    with _lock:
        OVERRIDES_PATH.unlink(missing_ok=True)
    return get_params()


def get_params() -> Dict[str, Any]:
    """Current tunable values plus their schema, grouped by matcher."""
    cfg = _read_yaml()
    values: Dict[str, Dict[str, Any]] = {}
    schema: List[Dict[str, Any]] = []
    for t in TUNABLES:
        raw = _get(cfg, t.yaml_path)
        values.setdefault(t.matcher, {})[t.name] = t.default if raw is None else t.kind(raw)
        schema.append(
            {
                "matcher": t.matcher,
                "name": t.name,
                "label": t.label,
                "type": t.kind.__name__,
                "min": t.minimum,
                "max": t.maximum,
                "yaml_path": ".".join(t.yaml_path),
            }
        )
    return {
        "values": values,
        "schema": schema,
        "available_crater_weights": available_crater_weights(),
        "has_overrides": OVERRIDES_PATH.exists(),
    }


def _coerce(t: Tunable, value: Any) -> Any:
    if t.name == "yolo_weights":
        if value in (None, ""):
            return None
        if value not in available_crater_weights():
            raise ConfigValidationError(f"crater.yolo_weights must be one of {available_crater_weights()}")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigValidationError(f"{t.matcher}.{t.name} must be a number")
    if t.kind is int and float(value) != int(value):
        raise ConfigValidationError(f"{t.matcher}.{t.name} must be an integer")
    value = t.kind(value)
    if t.minimum is not None and value < t.minimum or t.maximum is not None and value > t.maximum:
        raise ConfigValidationError(f"{t.matcher}.{t.name} must be between {t.minimum} and {t.maximum}")
    return value


def update_params(updates: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Validate ``{matcher: {name: value}}`` and store it in the overrides file.

    Unknown matchers or parameters are rejected; nothing is written unless
    every value is valid. matchers.yaml itself is never modified.
    """
    by_key = {(t.matcher, t.name): t for t in TUNABLES}
    coerced: List[Tuple[Tunable, Any]] = []
    for matcher, params in updates.items():
        if not isinstance(params, dict):
            raise ConfigValidationError(f"{matcher} must map parameter names to values")
        for name, value in params.items():
            t = by_key.get((matcher, name))
            if t is None:
                raise ConfigValidationError(f"Unknown parameter {matcher}.{name}")
            coerced.append((t, _coerce(t, value)))

    with _lock:
        overrides = _load(OVERRIDES_PATH)
        for t, value in coerced:
            _set(overrides, t.yaml_path, value)
        tmp = OVERRIDES_PATH.with_suffix(".yaml.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("# Written by the API (POST /api/config/matcher-params). Overrides matchers.yaml.\n")
            yaml.safe_dump(overrides, f, default_flow_style=False, sort_keys=False)
        os.replace(tmp, OVERRIDES_PATH)
    return get_params()


def matcher_kwargs(matcher_id: str) -> Dict[str, Any]:
    """Constructor config for ``matcher_id`` derived from matchers.yaml."""
    cfg = _read_yaml()
    section = cfg.get(matcher_id) or {}
    budget = _get(section, ("anms", "budget"))
    out: Dict[str, Any] = {}
    if matcher_id == "sift":
        if section.get("lowe_ratio") is not None:
            out["ratio_thresh"] = float(section["lowe_ratio"])
        if budget:
            out["num_keypoints"] = int(budget)
    elif matcher_id == "rift2":
        if section.get("num_scales"):
            out["n_scales"] = int(section["num_scales"])
        if section.get("num_orientations"):
            out["n_orientations"] = int(section["num_orientations"])
        if section.get("scale_space_octaves"):
            out["scale_space_octaves"] = int(section["scale_space_octaves"])
        if budget:
            out["num_keypoints"] = int(budget)
    elif matcher_id == "lnift":
        if budget:
            out["num_keypoints"] = int(budget)
    elif matcher_id == "lightglue":
        if section.get("max_keypoints"):
            out["max_keypoints"] = int(section["max_keypoints"])
        if "cpu_fallback" in section:
            out["cpu_fallback"] = bool(section["cpu_fallback"])
    elif matcher_id == "crater":
        if section.get("crater_density_gate") is not None:
            out["tau_c"] = float(section["crater_density_gate"])
        if section.get("gate_terrain_classes"):
            out["allowed_terrain"] = [str(t) for t in section["gate_terrain_classes"]]
        if section.get("min_crater_diameter_px"):
            out["hough_min_r"] = max(1, int(section["min_crater_diameter_px"]) // 2)
        weights = section.get("yolo_weights")
        if weights:
            out["yolo_weights"] = str(PROJECT_ROOT / weights)
    return out


def config_fingerprint() -> Tuple[int, int]:
    """Changes whenever either config file changes (used to rebuild cached matchers)."""

    def mtime(path: Path) -> int:
        try:
            return path.stat().st_mtime_ns
        except FileNotFoundError:
            return 0

    return mtime(CONFIG_PATH), mtime(OVERRIDES_PATH)
