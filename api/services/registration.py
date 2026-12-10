"""
api/services/registration.py
============================
Runs a real matcher on a pair and measures the result.

Everything this module reports is computed from the images:

- matches come from the project's matchers in ``src/matching``;
- inliers come from a MAGSAC++ homography fit (RANSAC when OpenCV has no
  USAC);
- ``residual_rmse_px`` is the inlier reprojection error under that fit;
- ``gt_rmse_px`` is the error of the fitted model against the known
  transform, measured on a grid of checkpoints. It exists only when the
  reference image was simulated from the source with a recorded warp, and
  is ``None`` otherwise;
- ``runtime_s`` is wall-clock time.

Nothing is scaled, padded or invented. When a matcher cannot run (missing
dependency, gated off, too few matches), the result says so.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Matchers the API can run, in the order the dashboard lists them.
MATCHER_IDS = ("sift", "lnift", "rift2", "lightglue", "crater")

MIN_MATCHES_FOR_MODEL = 8
INLIER_THRESHOLD_PX = 3.0
MAX_KEYPOINTS_RETURNED = 300
# Share of the returned sample reserved for outliers, so the viewer can show
# what MAGSAC++ rejected (a top-confidence cut is almost all inliers).
MAX_OUTLIER_SHARE = 0.3


def _matcher_factory(matcher_id: str) -> Callable[[], Any]:
    if matcher_id == "sift":
        from src.matching.sift import SIFTMatcher

        return SIFTMatcher
    if matcher_id == "lnift":
        from src.matching.lnift import LNIFTMatcher

        return LNIFTMatcher
    if matcher_id == "rift2":
        from src.matching.rift import RIFT2Matcher

        return RIFT2Matcher
    if matcher_id == "lightglue":
        from src.matching.lightglue import LightGlueMatcher

        return LightGlueMatcher
    if matcher_id == "crater":
        from src.matching.crater import CraterMatcher

        return CraterMatcher
    raise ValueError(f"Unknown matcher {matcher_id!r}")


_instances: Dict[tuple, Any] = {}
_instances_lock = threading.Lock()


def get_matcher(matcher_id: str) -> Any:
    """Return a matcher built from the current matcher config.

    Instances are cached (LightGlue loads its weights once) and rebuilt
    whenever configs/matchers.yaml or its overrides change.
    """
    from api.services.matcher_config import config_fingerprint, matcher_kwargs

    key = (matcher_id, config_fingerprint())
    with _instances_lock:
        if key not in _instances:
            for stale in [k for k in _instances if k[0] == matcher_id]:
                del _instances[stale]
            _instances[key] = _matcher_factory(matcher_id)(matcher_kwargs(matcher_id))
        return _instances[key]


def pair_match_kwargs(pair: Optional[Dict[str, Any]], matcher_id: str) -> Dict[str, Any]:
    """Per-pair inputs a matcher needs beyond the two images.

    The crater matcher is gated on crater density and terrain class, which
    live in the pair's manifest entry. Without them it sees a density of 0
    and skips every pair.
    """
    if matcher_id != "crater" or not pair:
        return {}
    density = pair.get("crater_density_per_km2")
    try:
        density = float(density) if density is not None else None
    except (TypeError, ValueError):
        density = None
    terrain = pair.get("terrain_class") or "unknown"
    src_gsd = (pair.get("src") or {}).get("gsd_m")
    ref_gsd = (pair.get("ref") or {}).get("gsd_m")
    kwargs: Dict[str, Any] = {
        # The manifest records one density for the scene; it applies to both images.
        "crater_density_src": density,
        "crater_density_ref": density,
        "terrain_src": terrain,
        "terrain_ref": terrain,
    }
    if src_gsd and ref_gsd:
        kwargs["gsd_ratio"] = float(src_gsd) / float(ref_gsd)
    return kwargs


@dataclass
class RegistrationResult:
    matcher: str
    status: str  # "registered" | "insufficient_matches" | "skipped" | "failed"
    reason: Optional[str] = None
    candidate_count: int = 0
    inlier_count: int = 0
    inlier_ratio: float = 0.0
    residual_rmse_px: Optional[float] = None
    gt_rmse_px: Optional[float] = None
    spatial_coverage: float = 0.0
    ncc_after_warp: Optional[float] = None
    ssim_after_warp: Optional[float] = None
    grid_density_std: Optional[float] = None
    homography_matrix: Optional[List[List[float]]] = None
    translation_dx_px: Optional[float] = None
    translation_dy_px: Optional[float] = None
    rotation_deg: Optional[float] = None
    scale_factor: Optional[float] = None
    runtime_s: float = 0.0
    keypoints: List[Dict[str, Any]] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        """Everything except the keypoint list."""
        data = asdict(self)
        data.pop("keypoints")
        return data


def _round(value: Optional[float], ndigits: int = 4) -> Optional[float]:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), ndigits)


def _coverage(points: np.ndarray, shape: tuple) -> float:
    """Fraction of the source image covered by the convex hull of the inliers."""
    if len(points) < 3:
        return 0.0
    hull = cv2.convexHull(points.astype(np.float32))
    area = float(cv2.contourArea(hull))
    return max(0.0, min(1.0, area / float(shape[0] * shape[1])))


def _ncc_after_warp(src: np.ndarray, ref: np.ndarray, H: np.ndarray) -> Optional[float]:
    """Normalised cross-correlation between ref and src warped onto ref."""
    warped, valid = _warp_valid(src, ref, H)
    if valid.sum() < 100:
        return None
    a = warped[valid].astype(np.float64)
    b = ref[valid].astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    denom = math.sqrt(float((a * a).sum() * (b * b).sum()))
    if denom == 0:
        return None
    return float((a * b).sum() / denom)


def _warp_valid(src: np.ndarray, ref: np.ndarray, H: np.ndarray):
    h, w = ref.shape[:2]
    warped = cv2.warpPerspective(src, H, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    valid = cv2.warpPerspective(np.full_like(src, 255, dtype=np.uint8), H, (w, h), borderValue=0) == 255
    return warped, valid


def _ssim_after_warp(src: np.ndarray, ref: np.ndarray, H: np.ndarray) -> Optional[float]:
    """Mean SSIM (Wang et al. 2004, 11x11 Gaussian, sigma 1.5) over the overlap."""
    warped, valid = _warp_valid(src, ref, H)
    valid = cv2.erode(valid.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    if valid.sum() < 100:
        return None
    x = warped.astype(np.float64)
    y = ref.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def blur(img: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(img, (11, 11), 1.5)

    mx, my = blur(x), blur(y)
    sxx = blur(x * x) - mx * mx
    syy = blur(y * y) - my * my
    sxy = blur(x * y) - mx * my
    ssim_map = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(ssim_map[valid].mean())


def _grid_density_std(points: np.ndarray, shape: tuple, cells: int = 8) -> Optional[float]:
    """Standard deviation of inlier counts over a cells x cells grid."""
    if len(points) == 0:
        return None
    h, w = shape[:2]
    gx = np.clip((points[:, 0] / w * cells).astype(int), 0, cells - 1)
    gy = np.clip((points[:, 1] / h * cells).astype(int), 0, cells - 1)
    counts = np.bincount(gy * cells + gx, minlength=cells * cells)
    return float(counts.std())


def _decompose(H: np.ndarray) -> Dict[str, float]:
    """Translation, rotation and mean scale of the affine part of H.

    Rotation follows OpenCV's getRotationMatrix2D convention (positive =
    counter-clockwise on screen), so it is directly comparable with the
    simulated warp recorded in ground_truth.json.
    """
    a, b, c, d = H[0, 0], H[0, 1], H[1, 0], H[1, 1]
    return {
        "translation_dx_px": float(H[0, 2]),
        "translation_dy_px": float(H[1, 2]),
        "rotation_deg": math.degrees(math.atan2(b - c, a + d)),
        "scale_factor": math.sqrt(abs(a * d - b * c)),
    }


def checkpoint_rmse(H: np.ndarray, truth: np.ndarray, shape: tuple, step: int = 32) -> float:
    """RMSE between the fitted model and the true transform on a grid of checkpoints.

    ``truth`` is a 2x3 affine or 3x3 homography mapping source to reference.
    """
    h, w = shape[:2]
    ys, xs = np.mgrid[step // 2 : h : step, step // 2 : w : step]
    pts = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float64).reshape(-1, 1, 2)
    T = np.vstack([truth, [0.0, 0.0, 1.0]]) if truth.shape == (2, 3) else truth
    est = cv2.perspectiveTransform(pts, H.astype(np.float64)).reshape(-1, 2)
    true = cv2.perspectiveTransform(pts, T.astype(np.float64)).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum((est - true) ** 2, axis=1))))


def _keypoint_sample(confidence: np.ndarray, inliers: np.ndarray) -> np.ndarray:
    """Indices of the matches to return, highest confidence first.

    Up to ``MAX_OUTLIER_SHARE`` of the sample is outliers; the rest is the
    most confident inliers. The full counts are reported separately
    (``candidate_count``, ``inlier_count``), so a sample never stands in for
    the totals.
    """
    by_conf = np.argsort(-confidence, kind="stable")
    out_idx = by_conf[~inliers[by_conf]]
    in_idx = by_conf[inliers[by_conf]]
    n_out = min(len(out_idx), int(MAX_KEYPOINTS_RETURNED * MAX_OUTLIER_SHARE))
    n_in = min(len(in_idx), MAX_KEYPOINTS_RETURNED - n_out)
    n_out = min(len(out_idx), MAX_KEYPOINTS_RETURNED - n_in)  # fill with outliers if inliers run out
    chosen = np.concatenate([in_idx[:n_in], out_idx[:n_out]])
    return chosen[np.argsort(-confidence[chosen], kind="stable")]


def register(
    src: np.ndarray,
    ref: np.ndarray,
    matcher_id: str = "sift",
    truth: Optional[np.ndarray] = None,
    **match_kwargs: Any,
) -> RegistrationResult:
    """Match ``src`` against ``ref`` with ``matcher_id`` and fit a homography."""
    if src.ndim == 3:
        src = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    if ref.ndim == 3:
        ref = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)

    t0 = time.perf_counter()
    try:
        matcher = get_matcher(matcher_id)
        result = matcher.match(src, ref, **match_kwargs)
    except ImportError as exc:
        return RegistrationResult(matcher=matcher_id, status="skipped", reason=f"dependency missing: {exc}")
    except Exception as exc:  # matcher bug: report, don't crash the API
        logger.exception("Matcher %s failed", matcher_id)
        return RegistrationResult(
            matcher=matcher_id, status="failed", reason=str(exc), runtime_s=time.perf_counter() - t0
        )

    params = result.matcher_params or {}
    n = int(result.count)
    out = RegistrationResult(matcher=matcher_id, status="registered", candidate_count=n)

    if n < MIN_MATCHES_FOR_MODEL:
        reason = params.get("failure_reason") or params.get("reason")
        out.status = "skipped" if params.get("gate_skip") else "insufficient_matches"
        out.reason = reason or f"{n} matches; at least {MIN_MATCHES_FOR_MODEL} are needed to fit a model"
        out.runtime_s = round(time.perf_counter() - t0, 3)
        return out

    src_pts = result.src_xy.reshape(-1, 1, 2).astype(np.float32)
    ref_pts = result.ref_xy.reshape(-1, 1, 2).astype(np.float32)
    method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
    H, mask = cv2.findHomography(src_pts, ref_pts, method, INLIER_THRESHOLD_PX)
    out.runtime_s = round(time.perf_counter() - t0, 3)

    if H is None or mask is None:
        out.status = "insufficient_matches"
        out.reason = "no consistent geometric model among the matches"
        return out

    inl = mask.ravel().astype(bool)
    proj = cv2.perspectiveTransform(src_pts, H).reshape(-1, 2)
    errors = np.linalg.norm(proj - result.ref_xy, axis=1)

    out.inlier_count = int(inl.sum())
    out.inlier_ratio = _round(out.inlier_count / n) or 0.0
    out.residual_rmse_px = _round(float(np.sqrt(np.mean(errors[inl] ** 2))) if inl.any() else None)
    out.spatial_coverage = _round(_coverage(result.src_xy[inl], src.shape)) or 0.0
    out.ncc_after_warp = _round(_ncc_after_warp(src, ref, H))
    out.ssim_after_warp = _round(_ssim_after_warp(src, ref, H))
    out.grid_density_std = _round(_grid_density_std(result.src_xy[inl], src.shape), 3)
    out.homography_matrix = [[_round(v, 6) for v in row] for row in H.tolist()]
    for key, value in _decompose(H).items():
        setattr(out, key, _round(value))
    if truth is not None:
        out.gt_rmse_px = _round(checkpoint_rmse(H, np.asarray(truth, dtype=np.float64), src.shape))
    if out.inlier_count < MIN_MATCHES_FOR_MODEL:
        # The model is rejected, so nothing derived from it is a measurement.
        out.status = "insufficient_matches"
        out.reason = f"only {out.inlier_count} inliers; at least {MIN_MATCHES_FOR_MODEL} are needed"
        for name in (
            "residual_rmse_px", "gt_rmse_px", "ncc_after_warp", "ssim_after_warp", "grid_density_std",
            "homography_matrix", "translation_dx_px", "translation_dy_px", "rotation_deg", "scale_factor",
        ):
            setattr(out, name, None)

    conf = result.confidence
    order = _keypoint_sample(conf, inl)
    out.keypoints = [
        {
            "id": int(rank + 1),
            "src_xy": [round(float(result.src_xy[i, 0]), 2), round(float(result.src_xy[i, 1]), 2)],
            "ref_xy": [round(float(result.ref_xy[i, 0]), 2), round(float(result.ref_xy[i, 1]), 2)],
            "confidence": round(float(conf[i]), 4),
            "is_inlier": bool(inl[i]),
            "is_shadow_outlier": False,
            "residual_px": round(float(errors[i]), 3),
            "refined_delta": [
                round(float(proj[i, 0] - result.ref_xy[i, 0]), 3),
                round(float(proj[i, 1] - result.ref_xy[i, 1]), 3),
            ],
            "refine_sharpness": 0.0,
        }
        for rank, i in enumerate(order)
    ]
    return out
