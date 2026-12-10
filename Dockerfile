# syntax=docker/dockerfile:1
# ==============================================================================
# Voyage: lunar co-registration API + dashboard in one image.
#
#   docker build -t voyage .
#   docker run -p 8000:8000 -e VOYAGE_API_KEY=change-me voyage
#
# Stages: dashboard build (Node) -> Python dependencies (with compilers)
# -> slim runtime (no compilers, non-root user).
# ==============================================================================

# ── Stage 1: dashboard ──
FROM node:25-slim AS frontend
WORKDIR /app/sih-dashboard
COPY sih-dashboard/package.json sih-dashboard/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY sih-dashboard/ ./
# Same-origin API: the backend serves the built dashboard.
ENV VITE_API_BASE_URL=""
RUN npm run build

# ── Stage 2: Python dependencies ──
FROM python:3.12-slim AS pydeps
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venv
# Downloads retry with a long timeout (torch is ~200 MB and slow links used
# to fail the build), and land in a BuildKit cache so a rebuild resumes.
ENV PATH="/opt/venv/bin:$PATH" PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
# CPU-only torch first (pinned), so pip never pulls the multi-GB CUDA wheels.
COPY requirements-torch.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    grep -v -E '^(torch|torchvision)([>=<~]|$)' requirements.txt > /tmp/reqs.txt \
    && pip install -r /tmp/reqs.txt \
    # Server image: swap the GUI OpenCV build (pulled in by ultralytics, needs
    # X11 libs) for the headless one with the same version.
    && CV_VERSION=$(python -c "import importlib.metadata as m; print(m.version('opencv-python'))") \
    && pip uninstall -y opencv-python \
    && pip install "opencv-python-headless==${CV_VERSION}"
# Bake the SuperPoint + LightGlue weights into the image (no download at request time).
ENV TORCH_HOME=/opt/torch-cache
RUN python -c "from lightglue import LightGlue, SuperPoint; SuperPoint(); LightGlue(features='superpoint')"

# ── Stage 3: runtime ──
FROM python:3.12-slim AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 voyage

WORKDIR /app
COPY --from=pydeps /opt/venv /opt/venv
COPY --from=pydeps /opt/torch-cache /opt/torch-cache
COPY api/ ./api/
COPY src/ ./src/
COPY configs/ ./configs/
COPY data/ ./data/
COPY models/ ./models/
COPY scripts/ ./scripts/
COPY --from=frontend /app/sih-dashboard/dist ./sih-dashboard/dist

# Runtime-writable paths: generated pairs, uploads manifest, matcher
# overrides (configs/matchers.local.yaml), results, Ultralytics settings.
RUN mkdir -p data/processed data/raw data/pairs data/runs results /app/.cache \
    && chown -R voyage:voyage data results configs /app/.cache

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TORCH_HOME=/opt/torch-cache \
    YOLO_CONFIG_DIR=/app/.cache/ultralytics \
    MPLCONFIGDIR=/app/.cache/matplotlib \
    PORT=8000

USER voyage
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -fsS "http://localhost:${PORT}/api/health" || exit 1

CMD ["sh", "-c", "exec uvicorn api.server:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
