"""
api/routes/pipeline.py
----------------------
Pipeline execution endpoints. ``POST /api/pipeline/run`` runs a real
matcher on a pair and returns measured registration metrics; runs are
persisted (api/services/run_history.py) for ``/status`` and ``/history``.
"""
from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from api.services import run_history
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



def _load_pair(pair_id: str) -> Optional[Dict[str, Any]]:
    """Metadata for a resolved pair (see api.pairs.pair_metadata)."""
    from api.pairs import pair_metadata

    return pair_metadata(pair_id)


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

    from api.pairs import resolve_pair_id
    from api.services.pair_generator import (
        PROCESSED_DIR,
        benchmark_entry,
        load_pair_record,
        measured_fields,
        pick_winner,
        save_pair_record,
    )
    from api.services.msm_routing import route_and_register
    from api.services.registration import pair_match_kwargs, register

    start_time = time.perf_counter()
    resolved = resolve_pair_id(request.pair_id)
    pair = _load_pair(resolved) if resolved else None
    if pair is None:
        raise HTTPException(status_code=404, detail=f"Pair '{request.pair_id}' not found")

    run_id = uuid.uuid4().hex[:12]
    stages: List[str] = []
    stage_times: Dict[str, float] = {}

    t = time.perf_counter()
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
        result = register(
            src, ref, request.matcher, truth=truth_arr, **pair_match_kwargs(pair, request.matcher)
        )
        all_results = [result]
        stage_times["match_and_verify"] = result.runtime_s
    stages.extend(["match", "geometric_verify", "evaluate"])

    benchmarks = dict(record.get("matcher_benchmarks") or {})
    for r in all_results:
        benchmarks[r.matcher] = benchmark_entry(r)
    record["matcher_benchmarks"] = benchmarks
    record["matcher_winner"] = pick_winner(benchmarks)
    # Telemetry and the 2D view describe the latest run, not pair generation.
    record.update(measured_fields(result))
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
    run_history.record(pipeline_result.model_dump())
    return pipeline_result


@router.get("/status/{run_id}")
async def get_pipeline_status(run_id: PairId):
    """One pipeline run by ID."""
    run = run_history.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    return run


@router.get("/history")
async def pipeline_history(
    limit: int = Query(100, ge=1, le=500),
    pair_id: Optional[str] = Query(None, max_length=128),
):
    """Recent pipeline runs, newest first (persisted across restarts)."""
    return run_history.recent(limit=limit, pair_id=pair_id.lower() if pair_id else None)
