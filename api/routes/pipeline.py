"""
api/routes/pipeline.py
----------------------
Pipeline execution endpoints. ``POST /api/pipeline/run`` runs a real
matcher on a pair and returns measured registration metrics; recent runs
are kept in memory for ``/status`` and ``/history``.
"""
from __future__ import annotations

import json
import logging
from collections import OrderedDict
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from api.manifest import find_pair
from api.security import BodyId, PairId

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/pipeline", tags=["pipeline"])

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


# ── Request / Response Models ──

class PipelineRunRequest(BaseModel):
    pair_id: BodyId
    # "auto" lets the Matcher Selection Model (MSM) route the pair.
    matcher: Literal["auto", "sift", "rift2", "lnift", "lightglue", "crater"] = "sift"
    options: Optional[Dict[str, Any]] = None

class PipelineStageUpdate(BaseModel):
    stage: str
    progress: float  # 0.0 to 1.0
    message: str

class PipelineResult(BaseModel):
    run_id: str
    pair_id: str
    status: str  # "completed" | "skipped" | "failed"
    matcher: str
    stages_completed: List[str]
    metrics: Optional[Dict[str, Any]] = None
    runtime_s: float
    timestamp: str


# ── Recent runs, kept in memory (bounded) ──
MAX_REMEMBERED_RUNS = 200
_jobs: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()


def _remember(run: Dict[str, Any]) -> None:
    _jobs[run["run_id"]] = run
    while len(_jobs) > MAX_REMEMBERED_RUNS:
        _jobs.popitem(last=False)

# Selenographic Landing Site Presets (bidirectional synchronization with frontend)
CRATER_PRESETS: Dict[str, Dict[str, Any]] = {
    "boguslawsky": {
        "pair_id": "boguslawsky",
        "name": "Boguslawsky Crater (South Pole)",
        "src": {"sensor": "OHRC", "product_id": "ch2_ohr_ncp_20200827_d18", "gsd_m": 0.31, "solar_incidence_deg": 68.2, "solar_azimuth_deg": 178.5},
        "ref": {"type": "NAC", "product_id": "nac_M123456789", "gsd_m": 0.50},
        "overlap_fraction": 0.94,
        "terrain_class": "polar_highland",
        "latitude_center_deg": -72.8,
        "longitude_center_deg": 43.1,
        "crater_density_per_km2": 4.7,
    },
    "manzinus": {
        "pair_id": "manzinus",
        "name": "Manzinus C (Sub-polar)",
        "src": {"sensor": "OHRC", "product_id": "ch2_ohr_ncp_20200901_d18", "gsd_m": 0.31, "solar_incidence_deg": 71.4, "solar_azimuth_deg": 162.3},
        "ref": {"type": "NAC", "product_id": "nac_M234567890", "gsd_m": 0.50},
        "overlap_fraction": 0.91,
        "terrain_class": "polar_highland",
        "latitude_center_deg": -67.5,
        "longitude_center_deg": 26.8,
        "crater_density_per_km2": 3.1,
    },
    "shackleton": {
        "pair_id": "shackleton",
        "name": "Shackleton Crater (Lunar South Pole)",
        "src": {"sensor": "OHRC", "product_id": "ch2_ohr_ncp_20210214_d18", "gsd_m": 0.25, "solar_incidence_deg": 88.9, "solar_azimuth_deg": 210.4},
        "ref": {"type": "NAC", "product_id": "nac_M345678901", "gsd_m": 0.50},
        "overlap_fraction": 0.88,
        "terrain_class": "polar",
        "latitude_center_deg": -89.9,
        "longitude_center_deg": 0.0,
        "crater_density_per_km2": 5.2,
    },
    "cabeus": {
        "pair_id": "cabeus",
        "name": "Cabeus Crater (South Polar PSR)",
        "src": {"sensor": "OHRC", "product_id": "ch2_ohr_ncp_20201015_d18", "gsd_m": 0.28, "solar_incidence_deg": 84.6, "solar_azimuth_deg": 195.2},
        "ref": {"type": "NAC", "product_id": "nac_M456789012", "gsd_m": 0.50},
        "overlap_fraction": 0.92,
        "terrain_class": "polar_highland",
        "latitude_center_deg": -84.9,
        "longitude_center_deg": -35.5,
        "crater_density_per_km2": 4.1,
    },
    "clavius": {
        "pair_id": "clavius",
        "name": "Clavius Crater (Southern Highlands)",
        "src": {"sensor": "OHRC", "product_id": "ch2_ohr_ncp_20201120_d18", "gsd_m": 0.35, "solar_incidence_deg": 62.1, "solar_azimuth_deg": 140.2},
        "ref": {"type": "NAC", "product_id": "nac_M567890123", "gsd_m": 0.50},
        "overlap_fraction": 0.96,
        "terrain_class": "highland",
        "latitude_center_deg": -58.4,
        "longitude_center_deg": -14.4,
        "crater_density_per_km2": 3.8,
    },
    "tycho": {
        "pair_id": "tycho",
        "name": "Tycho Crater (Central Highlands)",
        "src": {"sensor": "OHRC", "product_id": "ch2_ohr_ncp_20200812_d18", "gsd_m": 0.25, "solar_incidence_deg": 54.0, "solar_azimuth_deg": 115.0},
        "ref": {"type": "NAC", "product_id": "nac_M678901234", "gsd_m": 0.50},
        "overlap_fraction": 0.97,
        "terrain_class": "highland",
        "latitude_center_deg": -43.3,
        "longitude_center_deg": -11.2,
        "crater_density_per_km2": 2.4,
    },
    "equatorial_mare": {
        "pair_id": "equatorial_mare",
        "name": "Mare Tranquillitatis (Equatorial Mare)",
        "src": {"sensor": "OHRC", "product_id": "ch2_ohr_ncp_20210405_d18", "gsd_m": 0.25, "solar_incidence_deg": 35.0, "solar_azimuth_deg": 190.0},
        "ref": {"type": "NAC", "product_id": "nac_M789012345", "gsd_m": 0.50},
        "overlap_fraction": 0.98,
        "terrain_class": "equatorial_mare",
        "latitude_center_deg": 8.5,
        "longitude_center_deg": 31.4,
        "crater_density_per_km2": 1.2,
    },
}

def _load_pair(pair_id: str) -> Optional[Dict[str, Any]]:
    """Find a pair in the manifest by pair_id, falling back to processed data, crater catalog, or dynamic synthesis."""
    clean_id = pair_id.lower().strip()

    # 1. Direct match in crater presets
    if clean_id in CRATER_PRESETS:
        return CRATER_PRESETS[clean_id]

    # 2. Curated or uploaded pair manifest
    pair = find_pair(clean_id)
    if pair is not None:
        return pair

    # 3. Check processed folders in data/processed
    p_dir = PROJECT_ROOT / "data" / "processed" / clean_id
    if p_dir.is_dir():
        gt_file = p_dir / "ground_truth.json"
        gt_data = {}
        if gt_file.exists():
            try:
                with open(gt_file, "r", encoding="utf-8") as gf:
                    gt_data = json.load(gf)
            except Exception:
                pass
        return {
            "pair_id": clean_id,
            "name": clean_id.replace("_", " ").title(),
            "src": {"sensor": "OHRC", "product_id": f"ch2_ohr_ncp_{clean_id}", "gsd_m": 0.31, "solar_incidence_deg": 65.0, "solar_azimuth_deg": 180.0},
            "ref": {"type": "NAC", "product_id": f"lro_nac_{clean_id}", "gsd_m": 0.50},
            "overlap_fraction": 0.94,
            "terrain_class": "polar_highland" if "polar" in clean_id else "highland",
            "latitude_center_deg": -70.0,
            "longitude_center_deg": 40.0,
            "crater_density_per_km2": 3.8,
            "ground_truth": gt_data,
        }

    # 4. Fuzzy match in crater presets (e.g. 'crater_tycho' -> 'tycho')
    for key, val in CRATER_PRESETS.items():
        if key in clean_id or clean_id in key:
            return val

    # 5. Check CRATER_CATALOG from science.py
    from api.routes.science import CRATER_CATALOG, _synthesize_crater_from_query
    for c in CRATER_CATALOG:
        if c["id"] == clean_id or c["id"] in clean_id or clean_id in c["id"]:
            return {
                "pair_id": c["id"],
                "name": c["name"],
                "src": {"sensor": "OHRC", "product_id": f"ch2_ohr_ncp_{c['id']}", "gsd_m": 0.31 if abs(c["lat"]) > 60 else 0.50, "solar_incidence_deg": c["solar_incidence_deg"], "solar_azimuth_deg": c["solar_azimuth_deg"]},
                "ref": {"type": "NAC", "product_id": f"lro_nac_{c['id']}", "gsd_m": 0.50},
                "overlap_fraction": 0.93,
                "terrain_class": "polar_highland" if abs(c["lat"]) > 65 else ("highland" if "highland" in c.get("region", "").lower() else "mare"),
                "latitude_center_deg": c["lat"],
                "longitude_center_deg": c["lon"],
                "crater_density_per_km2": round(max(1.0, 5.5 - c["floor_inclination_deg"] * 0.15), 2),
            }

    # 6. Dynamically synthesize for any arbitrary queried lunar coordinates or crater
    synth = _synthesize_crater_from_query(clean_id)
    return {
        "pair_id": synth["id"],
        "name": synth["name"],
        "src": {"sensor": "OHRC", "product_id": f"ch2_ohr_ncp_{synth['id']}", "gsd_m": 0.35, "solar_incidence_deg": synth["solar_incidence_deg"], "solar_azimuth_deg": 180.0},
        "ref": {"type": "NAC", "product_id": f"lro_nac_{synth['id']}", "gsd_m": 0.50},
        "overlap_fraction": 0.90,
        "terrain_class": "polar_highland" if abs(synth["lat"]) > 65 else "highland",
        "latitude_center_deg": synth["lat"],
        "longitude_center_deg": synth["lon"],
        "crater_density_per_km2": 3.2,
    }


@router.post("/run", response_model=PipelineResult)
def run_pipeline(request: PipelineRunRequest):
    """
    Run the registration pipeline on a pair with the requested matcher.

    Stages: ingest (load or generate the pair images), match (the chosen
    matcher from src/matching), geometric_verify (MAGSAC++ homography),
    evaluate (residuals, checkpoint RMSE against the known warp when the
    reference was simulated, SSIM/NCC after warping). Every metric in the
    response is measured; the result is also merged into the pair's
    matcher_benchmarks so the dashboard can compare matchers that ran.
    """
    import cv2
    import numpy as np

    from api.routes.science import _resolve_pair_id
    from api.services.pair_generator import (
        PROCESSED_DIR,
        benchmark_entry,
        load_pair_record,
        pick_winner,
        save_pair_record,
    )
    from api.services.msm_routing import route_and_register
    from api.services.registration import register

    start_time = time.perf_counter()
    pair = _load_pair(request.pair_id)
    if pair is None:
        raise HTTPException(status_code=404, detail=f"Pair '{request.pair_id}' not found")

    run_id = uuid.uuid4().hex[:12]
    stages: List[str] = []
    stage_times: Dict[str, float] = {}

    t = time.perf_counter()
    resolved = _resolve_pair_id(request.pair_id)
    record = load_pair_record(resolved)
    pair_dir = PROCESSED_DIR / resolved
    src = cv2.imread(str(pair_dir / "src.jpg"), cv2.IMREAD_GRAYSCALE)
    ref = cv2.imread(str(pair_dir / "ref.jpg"), cv2.IMREAD_GRAYSCALE)
    if src is None or ref is None:
        raise HTTPException(status_code=500, detail=f"Pair images for '{resolved}' could not be read")
    stages.append("ingest")
    stage_times["ingest"] = round(time.perf_counter() - t, 3)

    truth_info = record.get("truth") or {}
    truth = truth_info.get("affine_src_to_ref")
    truth_arr = np.asarray(truth, dtype=np.float64) if truth else None
    msm_decision = None
    if request.matcher == "auto":
        t = time.perf_counter()
        result, all_results, msm_decision = route_and_register(pair, src, ref, truth_arr)
        stages.append("msm_route")
        stage_times["msm_route_and_match"] = round(time.perf_counter() - t, 3)
    else:
        result = register(src, ref, request.matcher, truth=truth_arr)
        all_results = [result]
        stage_times["match_and_verify"] = result.runtime_s
    stages.extend(["match", "geometric_verify", "evaluate"])

    benchmarks = dict(record.get("matcher_benchmarks") or {})
    for r in all_results:
        benchmarks[r.matcher] = benchmark_entry(r)
    record["matcher_benchmarks"] = benchmarks
    record["matcher_winner"] = pick_winner(benchmarks)
    save_pair_record(resolved, record)

    src_meta = pair.get("src", {})
    ref_meta = pair.get("ref", {})
    entry = benchmarks[result.matcher]
    metrics = {
        "pair_id": resolved,
        "matcher": result.matcher,
        "requested_matcher": request.matcher,
        "msm": msm_decision,
        "src_sensor": src_meta.get("sensor"),
        "src_gsd_m": src_meta.get("gsd_m"),
        "ref_type": ref_meta.get("type"),
        "ref_gsd_m": ref_meta.get("gsd_m"),
        "terrain_class": pair.get("terrain_class"),
        "latitude_center_deg": pair.get("latitude_center_deg"),
        "longitude_center_deg": pair.get("longitude_center_deg"),
        "solar_incidence_deg": src_meta.get("solar_incidence_deg"),
        "solar_azimuth_deg": src_meta.get("solar_azimuth_deg"),
        "rmse_px": entry["rmse_px"],
        "rmse_kind": entry["rmse_kind"],
        "gt_rmse_px": result.gt_rmse_px,
        "residual_rmse_px": result.residual_rmse_px,
        "ssim": result.ssim_after_warp,
        "ncc": result.ncc_after_warp,
        "inlier_ratio": result.inlier_ratio,
        "inlier_count": result.inlier_count,
        "candidate_count": result.candidate_count,
        "spatial_coverage": result.spatial_coverage,
        "grid_density_std": result.grid_density_std,
        "homography_matrix": result.homography_matrix,
        "rotation_deg": result.rotation_deg,
        "scale_factor": result.scale_factor,
        "translation_dx_px": result.translation_dx_px,
        "translation_dy_px": result.translation_dy_px,
        "pipeline_status": result.status,
        "reason": result.reason,
        "matcher_winner": record["matcher_winner"],
        "stage_times_s": stage_times,
    }

    pipeline_result = PipelineResult(
        run_id=run_id,
        pair_id=resolved,
        status={"registered": "completed", "skipped": "skipped"}.get(result.status, "failed"),
        matcher=result.matcher,
        stages_completed=stages,
        metrics=metrics,
        runtime_s=round(time.perf_counter() - start_time, 3),
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    _remember(pipeline_result.model_dump())
    return pipeline_result


@router.get("/status/{run_id}")
async def get_pipeline_status(run_id: PairId):
    """Check the status of a pipeline run."""
    if run_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    return _jobs[run_id]


@router.get("/history")
async def pipeline_history():
    """Return all completed pipeline runs."""
    return list(_jobs.values())
