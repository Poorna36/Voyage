"""
api/services/msm_routing.py
===========================
``matcher: "auto"``: let the Matcher Selection Model (MSM) choose.

1. Build the 13-feature vector from the pair record plus image statistics
   measured on the pair (texture contrast, mean gradient).
2. Ask ``src.selector.MatcherSelector`` for a routing decision
   (single matcher, primary + fallback, or all matchers).
3. Run the matchers it routes to and keep the best *measured* result.

The response carries the selector's probabilities and reason, so the
decision is auditable. If the model cannot be loaded, routing falls back
to SIFT and says so.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from api.services.registration import MATCHER_IDS, RegistrationResult, pair_match_kwargs, register

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MSM_CONFIG_PATH = PROJECT_ROOT / "configs" / "msm.yaml"

_selector = None
_selector_lock = threading.Lock()


def get_selector():
    """Load the selector once, with paths resolved against the project root."""
    global _selector
    with _selector_lock:
        if _selector is None:
            import yaml

            from src.selector.model import MatcherSelector

            cfg: Dict[str, Any] = {}
            if MSM_CONFIG_PATH.exists():
                with open(MSM_CONFIG_PATH, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f) or {}
            msm = dict(cfg.get("msm", {}))
            model_path = Path(msm.get("model_path", "models/msm_v1.pkl"))
            if not model_path.is_absolute():
                msm["model_path"] = str(PROJECT_ROOT / model_path)
            _selector = MatcherSelector({"msm": msm})
        return _selector


def image_statistics(src: np.ndarray, ref: np.ndarray) -> Dict[str, float]:
    """The image-derived MSM features: 8x8 local std and mean Sobel magnitude."""

    def contrast(img: np.ndarray) -> float:
        f = img.astype(np.float32)
        mean = cv2.blur(f, (8, 8))
        sq = cv2.blur(f * f, (8, 8))
        return float(np.sqrt(np.maximum(sq - mean * mean, 0)).mean())

    def gradient(img: np.ndarray) -> float:
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        return float(np.sqrt(gx * gx + gy * gy).mean())

    return {
        "src_texture_contrast": contrast(src),
        "ref_texture_contrast": contrast(ref),
        "src_mean_gradient": gradient(src),
        "ref_mean_gradient": gradient(ref),
        "masked_fraction": 0.0,
        "tile_count": 1,
    }


def _rank_key(result: RegistrationResult) -> Tuple[int, float]:
    rmse = result.gt_rmse_px if result.gt_rmse_px is not None else result.residual_rmse_px
    return (0 if result.status == "registered" else 1, rmse if rmse is not None else float("inf"))


def route_and_register(
    pair: Dict[str, Any],
    src: np.ndarray,
    ref: np.ndarray,
    truth: Optional[np.ndarray],
) -> Tuple[RegistrationResult, List[RegistrationResult], Dict[str, Any]]:
    """Return (best result, every result run, selector decision)."""
    from src.selector.features import extract_features

    decision: Dict[str, Any]
    try:
        selector = get_selector()
        features = extract_features(pair, image_statistics(src, ref))
        if not selector.is_loaded:
            raise RuntimeError(f"MSM model not loaded from {selector.model_path}")
        sel = selector.predict(features)
        decision = sel.to_dict()
        decision["features"] = features.to_dict()
        to_run = [m for m in sel.matchers_to_run if m in MATCHER_IDS] or ["sift"]
    except Exception as exc:
        logger.warning("MSM routing unavailable, falling back to SIFT: %s", exc)
        decision = {
            "selected_matcher": "sift",
            "routing_reason": f"msm_unavailable: {exc}",
            "matchers_to_run": ["sift"],
        }
        to_run = ["sift"]

    results = [register(src, ref, m, truth=truth, **pair_match_kwargs(pair, m)) for m in to_run]
    best = min(results, key=_rank_key)
    decision["matchers_run"] = to_run
    decision["chosen_after_measurement"] = best.matcher
    return best, results, decision
