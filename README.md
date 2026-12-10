# Voyage: Cross-Sensor Lunar Image Registration

Smart India Hackathon 2026, problem statement PS-26166.

Voyage registers Chandrayaan-2 imagery (OHRC, TMC-2, IIRS) against lunar
reference imagery (LRO NAC/WAC) and reports how well it did. It ships as a
FastAPI service with a React dashboard, a research pipeline under `src/`,
and a crater-detector training kit under `yolo/`.

[![CI](https://github.com/piyushshukla11/Voyage/actions/workflows/ci.yml/badge.svg)](https://github.com/piyushshukla11/Voyage/actions/workflows/ci.yml)

## What it does

- **Five matchers**, run for real on every request: SIFT, LNIFT, RIFT2,
  SuperPoint + LightGlue, and a crater-topology matcher (`src/matching`).
- **Geometric verification** with a MAGSAC++ homography, then measured
  metrics: inlier ratio, residual RMSE, SSIM/NCC after warping, inlier
  grid density, coverage and runtime.
- **Ground-truth scoring.** Generated pairs record the warp used to
  simulate the reference, so the fitted model is scored against truth on a
  checkpoint grid (`rmse_kind: checkpoint_vs_truth`).
- **Matcher Selection Model (MSM).** With `matcher: "auto"`, a trained
  selector routes each pair and reports its probabilities and reasoning.
- **Uploads.** PDS-4 XML/IMG, Edge-saved PDS-4 HTML pages, GeoTIFF/PNG/JPG
  and ZIP packages, with size and zip-safety limits.
- **Dashboard.** 3D globe, 2D alignment views with deep zoom, a Findings
  page, ISIS control-network and QGIS GCP exports of the real tie points,
  and an Engine panel for matcher parameters.

Nothing on the dashboard is invented. Values the backend did not measure
are `null` and shown as `—`; when the backend is offline the dashboard says
so and will not pretend to run.

## Quick start

### Docker (API and dashboard on one port)

```bash
docker compose up --build
# http://localhost:8000          dashboard
# http://localhost:8000/docs     API reference (OpenAPI)
```

### Local development

Requirements: Python 3.10+ (3.12 recommended) and Node 20.19+ or 22.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cpu   # CPU wheels
pip install -r requirements.txt -r requirements-dev.txt
python -m api.server                    # http://localhost:8000

cd sih-dashboard
npm ci
npm run dev                             # http://localhost:5173
```

The first LightGlue run downloads its weights (about 50 MB) unless you use
the Docker image, which has them built in.

## Configuration

All settings are environment variables with safe defaults.

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `8000` | API port |
| `LOG_LEVEL` | `INFO` | Python log level |
| `CORS_ORIGINS` | dev ports only | Extra allowed browser origins, comma-separated |
| `CORS_ORIGIN_REGEX` | unset | Optional regex for preview deployments |
| `VOYAGE_API_KEY` | unset | Enables writes that change server config (matcher parameters); clients send it as `X-API-Key`. Unset means those writes are disabled. |
| `VOYAGE_MAX_UPLOAD_MB` | `4096` | Total upload size per request |
| `VOYAGE_MAX_UPLOAD_FILES` | `64` | Files per upload |
| `VOYAGE_MAX_ZIP_UNCOMPRESSED_MB` | `8192` | Zip-bomb guard |
| `VOYAGE_MAX_ZIP_MEMBERS` | `5000` | Zip-bomb guard |
| `VITE_API_BASE_URL` | `http://localhost:8000` in dev, same origin in builds | Dashboard → API URL |

Matcher defaults live in `configs/matchers.yaml` (reviewed values with their
research notes). Changes made in the dashboard go to
`configs/matchers.local.yaml` (gitignored) and are merged on top.

## API

Interactive reference at `/docs`. The main endpoints:

| Method | Path | |
|---|---|---|
| GET | `/api/health` | Liveness |
| GET | `/api/ready` | Readiness (503 when the data volume is read-only, etc.) |
| GET | `/api/datasets/` | Pairs in the manifest (curated + uploads) |
| POST | `/api/datasets/upload` | Ingest files and register the new pair |
| GET | `/api/datasets/{pair_id}/image/{src\|ref}` | Pair imagery |
| GET | `/api/datasets/{pair_id}/crop` | Deep-zoom crop with local matches |
| POST | `/api/pipeline/run` | Run a matcher (`sift`, `lnift`, `rift2`, `lightglue`, `crater`, or `auto`) |
| GET | `/api/pipeline/history` | Recent runs, newest first (`?pair_id=`, `?limit=`); persisted in `data/runs/history.jsonl` |
| GET | `/api/science/telemetry/{pair_id}` | Measured registration telemetry |
| GET | `/api/science/keypoints/{pair_id}` | Measured matches with inlier flags |
| GET/POST | `/api/config/matcher-params` | Tunable matcher parameters (POST needs `X-API-Key`) |

## Repository layout

```text
api/            FastAPI app: routes, settings, security, services
  services/registration.py   runs matchers and measures results
  services/msm_routing.py    matcher="auto" via the Matcher Selection Model
  services/matcher_config.py matchers.yaml <-> matcher constructors
src/            Research pipeline (ingest, preprocessing, matching, registration, evaluation, selector)
configs/        Pipeline and matcher configuration
data/           Pair manifest, metadata, sample images (large rasters are not tracked)
models/         MSM model and crater detector weights
scripts/        Benchmarking, ingestion and dataset tools
quantum/        QUBO/QAOA correspondence research module
sih-dashboard/  React + Vite dashboard
yolo/           Crater detector training kit
docs/           Architecture, pipeline, data and validation specs
tests/          pytest suite
```

## Testing

```bash
ruff check .
pytest -q                       # about 20k tests, a few minutes
cd sih-dashboard && npm run lint && npm run build
```

CI runs all of the above on every pull request. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the workflow.

## Deployment

The root `Dockerfile` builds one image that serves the API and the
dashboard on the same origin (non-root user, LightGlue weights baked in,
health check on `/api/health`). See [RAILWAY_DEPLOYMENT.md](RAILWAY_DEPLOYMENT.md)
for Railway, or use `docker compose up --build` anywhere with Docker.
Every response carries an `X-Request-ID` header that also appears in the
server's access log.

## Known limitations

- **MSM v1** was trained on 8 samples. It misses two of its own acceptance
  criteria (AC1 selector accuracy 33% vs 50%; AC3 mean RMSE degradation
  +0.12 px vs +0.10 px); see the xfail in `tests/test_selector.py`. Retrain
  with `scripts/train_msm.py` on real per-matcher benchmark results.
- **Catalog targets** without uploaded data use generated imagery: a
  source patch plus a simulated reference (known warp + illumination
  gradient). Those numbers measure the engine, not real cross-sensor
  performance. Upload real OHRC/NAC pairs for that.
- **Safe-landing-zone figures** are image-gradient heuristics, not a
  DEM-based hazard analysis.

## Data provenance

- Chandrayaan-2 data: Indian Space Research Organisation (ISRO), via
  [ISSDC PRADAN](https://pradan.issdc.gov.in/).
- LRO data: NASA / GSFC / Arizona State University, via the
  [Lunar Orbital Data Explorer](https://ode.rsl.wustl.edu/moon/).
