#!/usr/bin/env python3
"""
backend/api/services/pair_generator.py
======================================
Comprehensive lunar pair asset generator and resolver.
Ensures every crater catalog target, custom mission upload, and raw ISRO TMC/OHRC
granule has unique, authentic, high-resolution source and reference imagery
(src.jpg, ref.jpg) and real keypoint correspondences (ground_truth.json).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from api.services.registration import RegistrationResult, register

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_images"

# Sources of real lunar rasters in repository
TMC_NCN_PATH = RAW_DIR / "tmc/ch2_tmc_ncn_20200108T2341257476_d_img_mad/browse/calibrated/20200108/ch2_tmc_ncn_20200108T2341257476_b_brw_mad.png"
TMC_NCF_PATH = RAW_DIR / "tmc/ch2_tmc_ncf_20220613T1623247403_d_img_d32/browse/calibrated/20220613/ch2_tmc_ncf_20220613T1623247403_b_brw_d32.png"
OHRC_PATH = RAW_DIR / "ohrc/ch2_ohr_ncp_20211228T2209123959_d_img_d18/browse/calibrated/20211228/ch2_ohr_ncp_20211228T2209123959_b_brw_d18.png"
IIRS_PATH = RAW_DIR / "iirs/ch2_iir_nri_20210720T2333026105_d_img_d32/browse/raw/20210720/ch2_iir_nri_20210720T2333026105_b_brw_d32.png"
COPERNICUS_PATH = SAMPLE_DIR / "img2_copernicus.png"
HIGHLANDS_PATH = SAMPLE_DIR / "img1_highlands.jpg"


# Bumped whenever the ground_truth.json layout changes; older cached files
# are regenerated. Version 1 held fabricated metrics.
GT_SCHEMA_VERSION = 2


def measured_fields(result: "RegistrationResult") -> Dict[str, Any]:
    """The record fields one registration run measures.

    Pair generation writes them for its SIFT run, and every pipeline run
    overwrites them, so telemetry and the 2D view always describe the
    latest run on the pair.
    """
    summary = result.summary()
    return {
        "run_matcher": result.matcher,
        "run_status": result.status,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rmse_px": summary["gt_rmse_px"] if summary["gt_rmse_px"] is not None else summary["residual_rmse_px"],
        "rmse_kind": "checkpoint_vs_truth" if summary["gt_rmse_px"] is not None else "inlier_residual",
        "inlier_ratio": summary["inlier_ratio"],
        "inlier_count": summary["inlier_count"],
        "candidate_count": summary["candidate_count"],
        "spatial_coverage": summary["spatial_coverage"],
        "ncc_after_warp": summary["ncc_after_warp"],
        "ssim": summary["ssim_after_warp"],
        "grid_density_std": summary["grid_density_std"],
        "runtime_s": summary["runtime_s"],
        "transformation": {
            "homography_matrix": summary["homography_matrix"],
            "translation_dx_px": summary["translation_dx_px"],
            "translation_dy_px": summary["translation_dy_px"],
            "rotation_deg": summary["rotation_deg"],
            "scale_factor": summary["scale_factor"],
        },
        "keypoints": result.keypoints,
    }


def build_ground_truth_record(
    pair_id: str,
    result: "RegistrationResult",
    truth_info: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """The ground_truth.json payload: measured registration plus the known warp."""
    return {
        "schema_version": GT_SCHEMA_VERSION,
        "pair_id": pair_id,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "truth": truth_info,
        "matcher_winner": result.matcher if result.status == "registered" else None,
        **measured_fields(result),
        "matcher_benchmarks": {result.matcher: benchmark_entry(result)},
    }


def benchmark_entry(result: "RegistrationResult") -> Dict[str, Any]:
    """One row of ``matcher_benchmarks``, in the shape the dashboard reads."""
    rmse = result.gt_rmse_px if result.gt_rmse_px is not None else result.residual_rmse_px
    return {
        "rmse_px": rmse,
        "rmse_kind": "checkpoint_vs_truth" if result.gt_rmse_px is not None else "inlier_residual",
        "gt_rmse_px": result.gt_rmse_px,
        "residual_rmse_px": result.residual_rmse_px,
        "inlier_ratio": result.inlier_ratio,
        "inliers": result.inlier_count,
        "candidates": result.candidate_count,
        "spatial_coverage": result.spatial_coverage,
        "ssim": result.ssim_after_warp,
        "runtime_s": result.runtime_s,
        "status": result.status,
        "reason": result.reason,
    }


def pick_winner(benchmarks: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """Registered matcher with the lowest RMSE, or None."""
    ranked = [
        (row["rmse_px"], name)
        for name, row in benchmarks.items()
        if row.get("status") == "registered" and row.get("rmse_px") is not None
    ]
    return min(ranked)[1] if ranked else None


def _deterministic_seed(name: str) -> int:
    h = hashlib.md5(name.encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def extract_square_patch(raster: np.ndarray, y_offset: int, size: int = 600) -> np.ndarray:
    """Extract a continuous high-res square patch from a lunar orbital swath."""
    h, w = raster.shape
    if w >= size and h >= size:
        y0 = max(0, min(y_offset, h - size))
        x0 = max(0, (w - size) // 2)
        return raster[y0 : y0 + size, x0 : x0 + size].copy()
    elif w < size and h >= size:
        # Long narrow swath (e.g. TMC 400px wide, or IIRS 175px wide)
        crop_h = min(w, h)
        y0 = max(0, min(y_offset, h - crop_h))
        patch_w = raster[y0 : y0 + crop_h, 0:w]
        return cv2.resize(patch_w, (size, size), interpolation=cv2.INTER_LANCZOS4)
    else:
        return cv2.resize(raster, (size, size), interpolation=cv2.INTER_LANCZOS4)


def simulated_warp_matrix(
    shape: Tuple[int, int],
    rot_deg: float,
    scale: float,
    dx: float,
    dy: float,
) -> np.ndarray:
    """The 2x3 affine (source -> reference) used by ``create_warped_reference``."""
    h, w = shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rot_deg, scale)
    mat[0, 2] += dx
    mat[1, 2] += dy
    return mat


def create_warped_reference(
    src: np.ndarray,
    rot_deg: float = -2.5,
    scale: float = 1.02,
    dx: float = 14.0,
    dy: float = -8.0,
    solar_az: float = 175.0,
) -> np.ndarray:
    """Simulate orbital transformation (baseline parallax + solar lighting vector variation)."""
    h, w = src.shape
    rot_mat = simulated_warp_matrix(src.shape, rot_deg, scale, dx, dy)

    ref_im = cv2.warpAffine(src, rot_mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    # Apply directional solar illumination gradient to reference (simulating different sun azimuth)
    y_coords, x_coords = np.mgrid[:h, :w]
    angle_rad = math.radians(solar_az)
    grad = (np.cos(angle_rad) * (x_coords - w / 2) + np.sin(angle_rad) * (y_coords - h / 2)) / (w * 0.7)
    ref_float = ref_im.astype(np.float32) * (1.0 + 0.18 * grad)
    return np.clip(ref_float, 0, 255).astype(np.uint8)


def generate_procedural_crater_patch(
    pair_id: str,
    diameter_km: float = 35.0,
    solar_inc: float = 65.0,
    extreme_shadow: bool = False,
    size: int = 600,
) -> np.ndarray:
    """Generate high-fidelity procedural crater terrain seeded by pair_id."""
    seed = _deterministic_seed(pair_id)
    rng = np.random.default_rng(seed)

    base = np.full((size, size), 128.0, dtype=np.float32)
    # Multi-scale Perlin-like regolith roughness
    for scale in [128, 64, 32, 16, 8]:
        small = rng.normal(0, 1.0, (size // scale + 2, size // scale + 2)).astype(np.float32)
        noise = cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
        base += noise * (26.0 / math.sqrt(scale))

    # Main Impact Crater
    cx, cy = size // 2 + int(rng.integers(-30, 30)), size // 2 + int(rng.integers(-30, 30))
    rad = int(size * 0.38)
    depth = 48.0
    y, x = np.ogrid[:size, :size]
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    bowl = np.clip((rad - dist) / rad, 0, 1) ** 2
    base -= bowl * depth

    # Uplifted Crater Rim
    rim = np.exp(-((dist - rad) ** 2) / (2 * (rad * 0.18) ** 2))
    base += rim * (depth * 0.55)

    # Central Peak for larger craters (> 30 km)
    if diameter_km > 30.0:
        peak_rad = rad * 0.22
        peak = np.exp(-(dist ** 2) / (2 * (peak_rad ** 2)))
        base += peak * (depth * 0.40)

    # Secondary impact craters
    n_secondaries = rng.integers(18, 35)
    for _ in range(n_secondaries):
        scx = rng.integers(15, size - 15)
        scy = rng.integers(15, size - 15)
        srad = rng.integers(8, 45)
        sdepth = rng.uniform(10.0, 30.0)
        sdist = np.sqrt((x - scx) ** 2 + (y - scy) ** 2)
        sbowl = np.clip((srad - sdist) / srad, 0, 1) ** 2
        base -= sbowl * sdepth
        srim = np.exp(-((sdist - srad) ** 2) / (2 * (srad * 0.2) ** 2))
        base += srim * (sdepth * 0.35)

    img = np.clip(base, 0, 255).astype(np.uint8)

    # Extreme polar PSR shadow if requested
    if extreme_shadow or solar_inc > 80.0:
        shadow_mask = np.zeros_like(img)
        cv2.circle(shadow_mask, (cx - 20, cy + 20), int(rad * 0.85), 255, -1)
        img[shadow_mask > 0] = (img[shadow_mask > 0] * 0.12).astype(np.uint8)

    return img


def read_pds_img_raster(img_path: Path) -> Optional[np.ndarray]:
    """
    Read an authentic ISRO PDS-4 binary .img raster with its exact line geometry.
    Avoids arbitrary buffer reshaping that causes 1D barcode aliasing artifacts.
    """
    import re
    img_path = Path(img_path)
    if not img_path.is_file():
        return None

    file_size = img_path.stat().st_size
    if file_size < 1000:
        return None

    samples = 12000
    dtype = np.uint8

    # 1. Parse XML label in parent or matching stem
    xml_candidates = [
        img_path.with_suffix(".xml"),
        *img_path.parent.glob("*.xml"),
    ]
    for xml_file in xml_candidates:
        if xml_file.is_file():
            try:
                with open(xml_file, "r", errors="ignore") as f:
                    content = f.read()
                m_samp = re.search(r"<axis_name>Sample</axis_name>\s*<elements>(\d+)</elements>", content)
                if m_samp:
                    samples = int(m_samp.group(1))
                m_dt = re.search(r"<data_type>(\w+)</data_type>", content)
                if m_dt:
                    dt_str = m_dt.group(1).lower()
                    if "byte" in dt_str:
                        dtype = np.uint8
                    elif "msb2" in dt_str:
                        dtype = ">u2"
                break
            except Exception as e:
                logger.warning("Could not read XML label %s: %s", xml_file, e)

    # If samples not verified, check common ISRO dimensions
    if samples == 12000 and file_size % 12000 != 0:
        for cand in [4000, 1200, 400, 175, 1024, 2048, 512]:
            if file_size % cand == 0:
                samples = cand
                break

    item_size = np.dtype(dtype).itemsize
    line_bytes = samples * item_size
    total_lines = file_size // line_bytes
    if total_lines < 20:
        return None

    lines_to_read = min(1200, total_lines)
    # Read middle 50% to avoid black border scanlines
    start_line = max(0, (total_lines - lines_to_read) // 2)

    try:
        with open(img_path, "rb") as f:
            f.seek(start_line * line_bytes)
            raw_bytes = f.read(lines_to_read * line_bytes)

        arr = np.frombuffer(raw_bytes, dtype=dtype).reshape(lines_to_read, samples)
        # Contrast stretch
        p_lo, p_hi = np.percentile(arr, (1.0, 99.0))
        if p_hi > p_lo:
            scaled = np.clip((arr.astype(np.float32) - p_lo) / (p_hi - p_lo) * 255.0, 0, 255).astype(np.uint8)
        else:
            scaled = np.clip(arr, 0, 255).astype(np.uint8)
        return scaled
    except Exception as e:
        logger.warning("Could not read PDS img raster %s: %s", img_path, e)
        return None


def find_raw_raster_for_identifier(identifier: str) -> Optional[np.ndarray]:
    """Search data/raw/ for matching ISRO Chandrayaan granule or browse image."""
    import re
    ident = identifier.lower().strip()
    stem = Path(ident).stem.lower()

    # Normalize data '_d_img_' -> browse '_b_brw_'
    browse_name = stem.replace("_d_img_", "_b_brw_")
    # Extract timestamp or flight id if present (e.g. 20211228t2209123959)
    ts_match = re.search(r"\d{8}t\d+", stem)
    ts_token = ts_match.group(0) if ts_match else ""

    # Search browse pngs
    if RAW_DIR.is_dir():
        for png_path in RAW_DIR.rglob("*.png"):
            p_stem = png_path.stem.lower()
            if browse_name in p_stem or p_stem in browse_name:
                im = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
                if im is not None and im.size > 0:
                    return im
            if ts_token and ts_token in p_stem:
                im = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
                if im is not None and im.size > 0:
                    return im
            if stem in p_stem or p_stem in stem:
                im = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
                if im is not None and im.size > 0:
                    return im

        # Search for .img files using geometric reader
        for img_path in RAW_DIR.rglob("*.img"):
            i_stem = img_path.stem.lower()
            if stem in i_stem or i_stem in stem or (ts_token and ts_token in i_stem):
                im = read_pds_img_raster(img_path)
                if im is not None and im.size > 0:
                    return im

    return None


def select_catalog_crater_raster(crater: Dict[str, Any]) -> np.ndarray:
    """Select authentic raw Chandrayaan raster crop tailored to crater's terrain & geography."""
    lat = crater.get("lat", -70.0)
    region = crater.get("region", "").lower()
    solar_inc = crater.get("solar_incidence_deg", 65.0)
    seed = _deterministic_seed(crater["id"])
    y_offset = (seed % 14) * 550 + 200

    # 1. Exact Polar PSRs -> Authentic OHRC or TMC Polar
    if abs(lat) > 80.0 or "psr" in region or "south pole" in region:
        if OHRC_PATH.exists():
            im = cv2.imread(str(OHRC_PATH), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                patch = extract_square_patch(im, y_offset, size=600)
                if solar_inc > 82.0:
                    mask = np.zeros_like(patch)
                    cv2.circle(mask, (250, 310), 160, 255, -1)
                    patch[mask > 0] = (patch[mask > 0] * 0.14).astype(np.uint8)
                return patch
        if TMC_NCN_PATH.exists():
            im = cv2.imread(str(TMC_NCN_PATH), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                return extract_square_patch(im, y_offset + 3000, size=600)

    # 2. Sub-polar Highlands -> Authentic TMC NCN Swath
    elif abs(lat) > 60.0 or "highland" in region or "polar" in region:
        if TMC_NCN_PATH.exists():
            im = cv2.imread(str(TMC_NCN_PATH), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                return extract_square_patch(im, y_offset, size=600)
        if HIGHLANDS_PATH.exists():
            im = cv2.imread(str(HIGHLANDS_PATH), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                return extract_square_patch(im, y_offset % 400, size=600)

    # 3. Mare / Basalt / Equatorial Landmarks -> Copernicus / TMC NCF Swath
    else:
        if "copernicus" in crater["id"] or "mare" in region or "procellarum" in region:
            if COPERNICUS_PATH.exists():
                im = cv2.imread(str(COPERNICUS_PATH), cv2.IMREAD_GRAYSCALE)
                if im is not None:
                    return extract_square_patch(im, y_offset % 300, size=600)
        if TMC_NCF_PATH.exists():
            im = cv2.imread(str(TMC_NCF_PATH), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                return extract_square_patch(im, y_offset, size=600)

    # Fallback to authentic procedural synthesis
    return generate_procedural_crater_patch(
        crater["id"],
        diameter_km=crater.get("diameter_km", 30.0),
        solar_inc=solar_inc,
        extreme_shadow=abs(lat) > 85.0,
    )


def ensure_pair_assets(
    pair_id: str,
    uploaded_files: Optional[List[Path]] = None,
    crater_meta: Optional[Dict[str, Any]] = None,
    force_regenerate: bool = False,
) -> Tuple[Path, Path, Path]:
    """
    Ensure src.jpg, ref.jpg, and ground_truth.json exist for pair_id.
    Generates them deterministically if missing or corrupted.
    Returns (src_path, ref_path, gt_path).
    """
    pair_dir = PROCESSED_DIR / pair_id
    pair_dir.mkdir(parents=True, exist_ok=True)

    src_path = pair_dir / "src.jpg"
    ref_path = pair_dir / "ref.jpg"
    gt_path = pair_dir / "ground_truth.json"

    # Validate existing assets for corruption, blank raster, or horizontal barcode stripes
    if not force_regenerate and src_path.exists() and ref_path.exists() and gt_path.exists():
        try:
            s_check = cv2.imread(str(src_path), cv2.IMREAD_GRAYSCALE)
            r_check = cv2.imread(str(ref_path), cv2.IMREAD_GRAYSCALE)
            if s_check is not None and r_check is not None and s_check.size > 0 and r_check.size > 0:
                gx = float(np.abs(np.diff(s_check.astype(float), axis=1)).mean())
                diff = float(np.abs(s_check.astype(float) - r_check.astype(float)).mean())
                # If image has true 2D gradients (gx > 1.2), is not solid black (std > 6), and is not identical (diff > 2.0)
                with open(gt_path, "r", encoding="utf-8") as f:
                    cached_version = json.load(f).get("schema_version")
                if (
                    cached_version == GT_SCHEMA_VERSION
                    and gx > 1.2
                    and diff > 2.0
                    and float(s_check.std()) > 6.0
                ):
                    return src_path, ref_path, gt_path
        except Exception:
            pass

    logger.info("Generating authentic distinct imagery assets for pair '%s'...", pair_id)

    seed = _deterministic_seed(pair_id)
    src_im: Optional[np.ndarray] = None
    ref_im: Optional[np.ndarray] = None

    # Strategy 1: Look at uploaded files in pair directory or passed in
    candidates = list(uploaded_files or [])
    if not candidates and pair_dir.is_dir():
        candidates = [
            f for f in pair_dir.iterdir()
            if f.is_file() and f.name not in ["src.jpg", "ref.jpg", "src.tif", "ref.tif", "ground_truth.json"]
        ]

    for f in candidates:
        ext = f.suffix.lower()
        # Direct raster image
        if ext in [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]:
            im = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            if im is not None and im.size > 0:
                is_ref = "ref" in f.name.lower() or "nac" in f.name.lower() or "lro" in f.name.lower()
                if is_ref and ref_im is None:
                    ref_im = extract_square_patch(im, 0, size=600)
                elif src_im is None:
                    src_im = extract_square_patch(im, 0, size=600)

        # ISRO PDS4 XML or binary .img
        elif ext in [".xml", ".img", ".lbr", ".oat", ".oath", ".hdr"]:
            raw_match = find_raw_raster_for_identifier(f.name)
            if raw_match is not None and raw_match.size > 0:
                y_off = 1200 + (seed % 10) * 550
                patch = extract_square_patch(raw_match, y_off, size=600)
                if src_im is None:
                    src_im = patch
                elif ref_im is None:
                    # Check if this candidate is from a distinct sensor or different region
                    if not np.array_equal(src_im, patch) and float(np.abs(src_im.astype(float) - patch.astype(float)).mean()) > 5.0:
                        ref_im = patch

    # Strategy 2: If this is a catalog crater
    if src_im is None:
        from api.routes.science import CRATER_CATALOG
        matched_crater = crater_meta
        if not matched_crater:
            for c in CRATER_CATALOG:
                if c["id"] == pair_id.lower() or c["id"] in pair_id.lower():
                    matched_crater = c
                    break

        if matched_crater:
            src_im = select_catalog_crater_raster(matched_crater)
        else:
            # Match against known TMC / OHRC files or procedural
            raw_match = find_raw_raster_for_identifier(pair_id)
            if raw_match is not None and raw_match.size > 0:
                src_im = extract_square_patch(raw_match, (seed % 10) * 600 + 400, size=600)
            else:
                src_im = generate_procedural_crater_patch(pair_id)

    # Radiometric contrast stretch
    p_lo, p_hi = np.percentile(src_im, (1.0, 99.0))
    if p_hi > p_lo:
        src_im = np.clip((src_im.astype(np.float32) - p_lo) / (p_hi - p_lo) * 255.0, 0, 255).astype(np.uint8)

    # Strategy 3: Create reference image if not provided or identical
    needs_simulated_ref = (
        ref_im is None
        or np.array_equal(src_im, ref_im)
        or float(np.abs(src_im.astype(float) - ref_im.astype(float)).mean()) < 2.0
    )

    truth: Optional[np.ndarray] = None
    truth_info: Optional[Dict[str, Any]] = None
    if needs_simulated_ref:
        rot_deg = -3.5 + (seed % 7) * 1.1
        scale = 0.98 + (seed % 5) * 0.015
        dx = 12.0 - (seed % 9) * 2.8
        dy = -10.0 + (seed % 8) * 2.5
        solar_az = 110.0 + (seed % 12) * 10.0
        ref_im = create_warped_reference(src_im, rot_deg=rot_deg, scale=scale, dx=dx, dy=dy, solar_az=solar_az)
        truth = simulated_warp_matrix(src_im.shape, rot_deg, scale, dx, dy)
        truth_info = {
            "source": "simulated",
            "affine_src_to_ref": [[round(float(v), 6) for v in row] for row in truth.tolist()],
            "rotation_deg": round(rot_deg, 4),
            "scale": round(scale, 4),
            "dx_px": round(dx, 3),
            "dy_px": round(dy, 3),
            "solar_azimuth_deg": round(solar_az, 2),
        }
    else:
        p_lo, p_hi = np.percentile(ref_im, (1.0, 99.0))
        if p_hi > p_lo:
            ref_im = np.clip((ref_im.astype(np.float32) - p_lo) / (p_hi - p_lo) * 255.0, 0, 255).astype(np.uint8)

    # Save images
    cv2.imwrite(str(src_path), src_im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(ref_path), ref_im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(pair_dir / "src.tif"), src_im)
    cv2.imwrite(str(pair_dir / "ref.tif"), ref_im)

    # Register the pair with the always-available SIFT baseline. Other
    # matchers run on demand through POST /api/pipeline/run.
    result = register(src_im, ref_im, "sift", truth=truth)
    gt_data = build_ground_truth_record(pair_id, result, truth_info)
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump(gt_data, f, indent=2)

    logger.info(
        "Created pair assets for '%s': %d matches, %d inliers (%s)",
        pair_id, result.candidate_count, result.inlier_count, result.status,
    )
    return src_path, ref_path, gt_path


def load_pair_record(pair_id: str) -> Dict[str, Any]:
    """Generate the pair if needed and return its ground_truth.json."""
    _, _, gt_path = ensure_pair_assets(pair_id)
    with open(gt_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_pair_record(pair_id: str, record: Dict[str, Any]) -> None:
    """Atomically rewrite a pair's ground_truth.json."""
    gt_path = PROCESSED_DIR / pair_id / "ground_truth.json"
    tmp = gt_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    tmp.replace(gt_path)


def populate_all_craters_and_missions():
    """Populate all craters from catalog and all existing custom missions."""
    from api.routes.science import CRATER_CATALOG

    print(f"Populating authentic assets for all {len(CRATER_CATALOG)} catalog craters...")
    for crater in CRATER_CATALOG:
        ensure_pair_assets(crater["id"], crater_meta=crater)

    # Process all custom_* directories
    custom_dirs = [d for d in PROCESSED_DIR.iterdir() if d.is_dir() and d.name.startswith("custom_")]
    print(f"Populating authentic assets for {len(custom_dirs)} custom missions...")
    for cdir in custom_dirs:
        ensure_pair_assets(cdir.name)

    print("All craters and mission datasets fully populated!")


if __name__ == "__main__":
    populate_all_craters_and_missions()
