#!/usr/bin/env python3
"""
env_config.py
=============
Central Environment Setup Module for Lunar Crater Detection.

Keeps PyTorch, Ultralytics, HuggingFace and temp files inside the kit folder
(yolo/) and points exported weights at the repository's models/ folder.
"""

import os
import sys
from pathlib import Path

IS_WINDOWS = os.name == "nt"

if IS_WINDOWS:
    # Single-thread BLAS/OMP pools avoid memory exhaustion on Windows hosts.
    # Elsewhere they would only slow training down.
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
        os.environ.setdefault(var, "1")

    # Add PyTorch's CUDA DLL directory to the DLL search path.
    torch_lib_path = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
    if torch_lib_path.exists():
        try:
            os.add_dll_directory(str(torch_lib_path))
            os.environ["PATH"] = str(torch_lib_path) + os.pathsep + os.environ.get("PATH", "")
        except Exception:
            pass

    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:
        pass

# The kit lives in <repo>/yolo/. Datasets, runs and caches stay inside the
# kit; exported weights go to <repo>/models/, where the crater matcher
# (src/matching/crater.py) loads them.
KIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = KIT_DIR.parent

CACHE_DIR = KIT_DIR / ".cache"
CONFIG_DIR = KIT_DIR / ".config"
TMP_DIR = KIT_DIR / ".tmp"
DOWNLOADS_DIR = KIT_DIR / "downloads"
DATASET_DIR = KIT_DIR / "dataset"
WEIGHTS_DIR = KIT_DIR / "weights"
MODELS_DIR = REPO_ROOT / "models"
RUNS_DIR = KIT_DIR / "runs"
RESULTS_DIR = KIT_DIR / "results"
SAMPLE_IMAGES_DIR = KIT_DIR / "data" / "sample_images"

# Ensure the working directories exist
for d in [
    CACHE_DIR,
    CONFIG_DIR,
    CONFIG_DIR / "ultralytics",
    CACHE_DIR / "torch",
    CACHE_DIR / "huggingface",
    TMP_DIR,
    DOWNLOADS_DIR,
    DATASET_DIR,
    WEIGHTS_DIR,
    MODELS_DIR,
    RUNS_DIR,
    RESULTS_DIR,
    SAMPLE_IMAGES_DIR,
]:
    d.mkdir(parents=True, exist_ok=True)

# Set environment variables BEFORE importing torch / ultralytics
os.environ["ULTRALYTICS_CONFIG_DIR"] = str((CONFIG_DIR / "ultralytics").resolve())
os.environ["YOLO_CONFIG_DIR"] = str((CONFIG_DIR / "ultralytics").resolve())
os.environ["TORCH_HOME"] = str((CACHE_DIR / "torch").resolve())
os.environ["HF_HOME"] = str((CACHE_DIR / "huggingface").resolve())
os.environ["TMPDIR"] = str(TMP_DIR.resolve())
os.environ["TEMP"] = str(TMP_DIR.resolve())
os.environ["TMP"] = str(TMP_DIR.resolve())

# Try to configure Ultralytics settings if installed
try:
    from ultralytics import settings
    settings.update({
        "datasets_dir": str(DATASET_DIR.resolve()).replace("\\", "/"),
        "weights_dir": str(WEIGHTS_DIR.resolve()).replace("\\", "/"),
        "runs_dir": str(RUNS_DIR.resolve()).replace("\\", "/"),
    })
except Exception:
    pass

print(f"[ENV OK] caches, datasets and runs under {KIT_DIR}; exported weights to {MODELS_DIR}")
