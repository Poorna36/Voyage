"""
backend/api/server.py
=====================
Main FastAPI application for the Chandrayaan-2 Lunar Image
Correspondence Pipeline (SIH 2026 PS-26166).

Provides CORS-enabled REST API bridge between the Python backend
pipeline and the React/Vite frontend dashboard.

Usage:
    python -m api.server
    # or
    uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# ── Ensure project root is on sys.path ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.routes import datasets, config, pipeline, metrics, science  # noqa: E402

from api import __version__  # noqa: E402
from api import observability  # noqa: E402

# ── Logging (LOG_LEVEL env, default INFO) ──
observability.configure_logging()
logger = logging.getLogger("api.server")

# ── FastAPI Application ──
app = FastAPI(
    title="SIH26166 — Lunar Correspondence Pipeline API",
    description=(
        "REST API bridge for the Chandrayaan-2 multi-sensor lunar image "
        "registration and landing safety verification pipeline. "
        "Serves dataset manifests, pipeline configurations, registration "
        "metrics, and orchestrates pipeline execution."
    ),
    version=__version__,
    docs_url="/docs",
    redoc_url="/redoc",
)

import os

# ── CORS Middleware ──
# Only explicit origins (dev servers + CORS_ORIGINS) and, optionally, a
# CORS_ORIGIN_REGEX for preview deployments. Never a catch-all: with
# credentials allowed, a catch-all lets any website call the API as the user.
from api.settings import get_settings  # noqa: E402

_settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_settings.cors_origins,
    allow_origin_regex=_settings.cors_origin_regex,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)

# Request IDs, access log, JSON 500s without internals.
observability.install(app)

# ── Register Route Modules ──
app.include_router(datasets.router)
app.include_router(config.router)
app.include_router(pipeline.router)
app.include_router(metrics.router)
app.include_router(science.router)


# ── Health & readiness ──
@app.get("/api/health")
async def health_check():
    """Liveness: the process is up and serving requests."""
    return {"status": "online", "service": "voyage-api", "version": __version__}


@app.get("/api/ready")
def readiness_check():
    """Readiness: dependencies the pipeline needs are usable.

    Returns 503 with the failing checks when the service should not take
    traffic (for example a read-only data volume).
    """
    import tempfile

    from fastapi.responses import JSONResponse

    from api.manifest import MANIFEST_PATH
    from api.services import pair_generator
    from api.services.msm_routing import get_selector

    checks: dict = {}
    processed = pair_generator.PROCESSED_DIR
    try:
        processed.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=processed):
            pass
        checks["processed_dir_writable"] = True
    except OSError:
        checks["processed_dir_writable"] = False
    checks["manifest_present"] = MANIFEST_PATH.exists()
    try:
        import cv2  # noqa: F401

        checks["opencv"] = True
    except ImportError:
        checks["opencv"] = False
    try:
        checks["msm_model_loaded"] = bool(get_selector().is_loaded)
    except Exception:
        checks["msm_model_loaded"] = False

    # MSM is optional (auto routing falls back to SIFT); the rest are required.
    required = ("processed_dir_writable", "manifest_present", "opencv")
    ready = all(checks[k] for k in required)
    body = {"status": "ready" if ready else "not_ready", "version": __version__, "checks": checks}
    return JSONResponse(status_code=200 if ready else 503, content=body)


@app.get("/")
async def root():
    """Root redirect to API docs or dashboard."""
    frontend_dist = PROJECT_ROOT / "sih-dashboard" / "dist"
    if not frontend_dist.exists():
        frontend_dist = PROJECT_ROOT / "static"
    if frontend_dist.exists() and (frontend_dist / "index.html").exists():
        from fastapi.responses import FileResponse
        return FileResponse(frontend_dist / "index.html")

    return {
        "message": "Voyage lunar co-registration API",
        "docs": "/docs",
        "health": "/api/health",
        "endpoints": {
            "datasets": "/api/datasets/",
            "dataset_stats": "/api/datasets/stats",
            "metrics": "/api/metrics/",
            "pipeline_run": "/api/pipeline/run",
            "pipeline_history": "/api/pipeline/history",
            "config": "/api/config/",
            "config_matchers": "/api/config/matchers",
            "science_slz": "/api/science/slz/{scene_id}",
            "science_spectral": "/api/science/spectral/{scene_id}",
            "science_keypoints": "/api/science/keypoints/{pair_id}",
            "science_craters": "/api/science/craters/",
        },
    }


# ── Static File / SPA Fallback Serving ──
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

frontend_dist = PROJECT_ROOT / "sih-dashboard" / "dist"
if not frontend_dist.exists():
    frontend_dist = PROJECT_ROOT / "static"

if frontend_dist.exists() and (frontend_dist / "index.html").exists():
    assets_dir = frontend_dist / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="static_assets")

    cesium_dir = frontend_dist / "cesium"
    if cesium_dir.exists():
        app.mount("/cesium", StaticFiles(directory=str(cesium_dir)), name="static_cesium")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        if full_path.startswith(("api/", "docs", "redoc", "openapi.json")):
            from fastapi import HTTPException
            raise HTTPException(status_code=404, detail="Not Found")
        dist_root = frontend_dist.resolve()
        file_path = (frontend_dist / full_path).resolve()
        inside = file_path == dist_root or dist_root in file_path.parents
        if full_path and inside and file_path.is_file():
            return FileResponse(file_path)
        return FileResponse(frontend_dist / "index.html")


# ── Direct execution ──
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(
        "api.server:app",
        host="0.0.0.0",
        port=port,
        reload=False,
        log_level="info",
    )
