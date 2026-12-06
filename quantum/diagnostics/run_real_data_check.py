#!/usr/bin/env python3
"""
quantum/diagnostics/run_real_data_check.py
==========================================
Executes Task 5 Real Data Inspection and Baseline Evaluation.
Inspects data/pairs/manifest.jsonl against disk contents, determines ground-truth provenance,
and evaluates matchers on available real texture imagery.
Saves to quantum/results/real_data_check.json.
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
import sys
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quantum.benchmark import eval_matches_comprehensive, make_benchmark_pair
from quantum.classical_baseline import (
    ClassicalSimulatedAnnealer,
    HungarianSolver,
    SpectralMatchingSolver,
    sift_ransac_baseline,
)
from quantum.matcher_qubo import QUBOMatcher
from quantum.qubo_builder import QUBOBuilder

RESULTS_DIR = REPO_ROOT / "quantum" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def inspect_manifest() -> List[Dict[str, Any]]:
    manifest_path = REPO_ROOT / "data" / "pairs" / "manifest.jsonl"
    inspections = []
    if not manifest_path.exists():
        return inspections

    with open(manifest_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            pair_id = entry.get("pair_id", "unknown")
            src_prod = entry.get("src", {}).get("product_id", "unknown")
            src_path = entry.get("src", {}).get("cub_path", "")
            ref_path = entry.get("ref", {}).get("path", "")
            gt_path = entry.get("gt_path", "")

            src_exists = (REPO_ROOT / src_path).exists() if src_path else False
            ref_exists = (REPO_ROOT / ref_path).exists() if ref_path else False
            gt_exists = (REPO_ROOT / gt_path).exists() if gt_path else False

            files_on_disk = src_exists and ref_exists

            # Ground truth status
            if gt_exists:
                gt_status = "Present on disk"
            elif gt_path:
                gt_status = f"Specified in manifest ({gt_path}) but file absent from disk (.gitkeep only)"
            else:
                gt_status = "No ground truth specified in manifest"

            inspections.append({
                "pair_id": pair_id,
                "product_id": src_prod,
                "src_path": src_path,
                "ref_path": ref_path,
                "gt_path": gt_path,
                "src_exists": src_exists,
                "ref_exists": ref_exists,
                "gt_exists": gt_exists,
                "files_on_disk": files_on_disk,
                "gt_status": gt_status,
            })
            if len(inspections) >= 10:  # Sample the first 10 manifest pairs
                break

    return inspections


def evaluate_real_texture_pair(test_seeds: List[int] = list(range(200, 230))) -> Dict[str, Any]:
    print("Evaluating matchers on real lunar texture pair (real_texture_synthetic_warp)...")
    frozen_file = RESULTS_DIR / "hyperparameters_frozen.json"
    if frozen_file.exists():
        with open(frozen_file) as f:
            f_params = json.load(f).get("frozen_parameters", {})
        tau = float(f_params.get("tau", 0.70))
        pair_weight = float(f_params.get("pair_weight", 1.0))
    else:
        tau = 0.70
        pair_weight = 1.0

    annealer = ClassicalSimulatedAnnealer(n_sweeps=250, n_reads=3, seed=42)
    h_plain = HungarianSolver(confidence_threshold=0.20, restrict_below_threshold=False)
    h_thresh = HungarianSolver(confidence_threshold=tau, restrict_below_threshold=True)
    sm_solver = SpectralMatchingSolver(conf_thresh=tau)

    methods = [
        "sift_ratio_ransac",
        "sift_noratio_ransac",
        "hungarian_dense",
        "hungarian_thresholded",
        "spectral_matching",
        "sa_v3",
    ]
    accum = {m: [] for m in methods}

    for seed in test_seeds:
        pair = make_benchmark_pair("real_texture_synthetic_warp", seed=seed)
        src, ref, H_true = pair["src"], pair["ref"], pair["H_true"]
        scale = pair["scale"]
        n_possible = pair["n_possible"]
        gsd_ratio = 1.0 / scale if scale > 0 else 1.0

        # SIFT baselines
        t0 = time.time()
        sr = sift_ransac_baseline(src, ref, ratio_thresh=0.75, n_features=50)
        ev_sr = eval_matches_comprehensive(sr["src_xy"], sr["ref_xy"], H_true, n_possible=n_possible)
        ev_sr["runtime_s"] = time.time() - t0
        ev_sr["f1"] = (2.0 * ev_sr["precision"] * ev_sr["recall"] / (ev_sr["precision"] + ev_sr["recall"])) if (ev_sr["precision"] + ev_sr["recall"]) > 0 else 0.0
        accum["sift_ratio_ransac"].append(ev_sr)

        t0 = time.time()
        snr = sift_ransac_baseline(src, ref, ratio_thresh=1.0, n_features=50)
        ev_snr = eval_matches_comprehensive(snr["src_xy"], snr["ref_xy"], H_true, n_possible=n_possible)
        ev_snr["runtime_s"] = time.time() - t0
        ev_snr["f1"] = (2.0 * ev_snr["precision"] * ev_snr["recall"] / (ev_snr["precision"] + ev_snr["recall"])) if (ev_snr["precision"] + ev_snr["recall"]) > 0 else 0.0
        accum["sift_noratio_ransac"].append(ev_snr)

        # Graph / QUBO keypoints
        matcher = QUBOMatcher({"formulation_version": "v3", "num_keypoints": 50, "max_pairs": 60})
        kp_src, kp_ref, des_src, des_ref = matcher._extract_keypoints(src, ref, None, None)
        if len(kp_src) < 2 or len(kp_ref) < 2:
            continue

        src_xy = np.array([k.pt for k in kp_src], dtype=np.float32)
        ref_xy = np.array([k.pt for k in kp_ref], dtype=np.float32)
        src_scales = np.array([k.size for k in kp_src], dtype=np.float32)
        ref_scales = np.array([k.size for k in kp_ref], dtype=np.float32)
        src_angles = np.array([k.angle for k in kp_src], dtype=np.float32)
        ref_angles = np.array([k.angle for k in kp_ref], dtype=np.float32)

        builder = QUBOBuilder(formulation_version="v3", tau=tau, pair_weight=pair_weight, scale_normalization=True)
        qdata = builder.build(src_xy, ref_xy, des_src, des_ref, src_scales, ref_scales, src_angles, ref_angles, gsd_ratio)
        Q = qdata["Q"]
        pairs = qdata["pairs"]
        unary = qdata["unary"]

        def get_pts(sol):
            sel = np.where(sol == 1)[0]
            if len(sel) == 0:
                return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
            p_sel = [pairs[k] for k in sel]
            return np.array([src_xy[i] for i, j in p_sel], dtype=np.float32), np.array([ref_xy[j] for i, j in p_sel], dtype=np.float32)

        def eval_and_append(name, s_pts, r_pts, rt):
            ev = eval_matches_comprehensive(s_pts, r_pts, H_true, n_possible=n_possible)
            p, r = ev["precision"], ev["recall"]
            ev["f1"] = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
            ev["runtime_s"] = rt
            accum[name].append(ev)

        # Hungarian plain
        t0 = time.time()
        res_hp = h_plain.solve(unary, pairs, src_xy, ref_xy)
        s_hp, r_hp = get_pts(res_hp["solution"])
        eval_and_append("hungarian_dense", s_hp, r_hp, time.time() - t0)

        # Hungarian thresholded
        t0 = time.time()
        res_ht = h_thresh.solve(unary, pairs, src_xy, ref_xy)
        s_ht, r_ht = get_pts(res_ht["solution"])
        eval_and_append("hungarian_thresholded", s_ht, r_ht, time.time() - t0)

        # Spectral matching
        t0 = time.time()
        res_sm = sm_solver.solve(unary, pairs, src_xy, ref_xy, src_scales, ref_scales, src_angles, ref_angles, gsd_ratio)
        s_sm, r_sm = get_pts(res_sm["solution"])
        eval_and_append("spectral_matching", s_sm, r_sm, time.time() - t0)

        # SA v3
        t0 = time.time()
        sol_sa = annealer.solve(Q)["solution"]
        s_sa, r_sa = get_pts(sol_sa)
        eval_and_append("sa_v3", s_sa, r_sa, time.time() - t0)

    res_summary = {}
    for m in methods:
        runs = accum[m]
        res_summary[m] = {
            "matches_mean": float(np.mean([r["n_matches"] for r in runs])) if runs else 0.0,
            "inliers_mean": float(np.mean([r["inliers"] for r in runs])) if runs else 0.0,
            "precision_mean": float(np.mean([r["precision"] for r in runs])) if runs else 0.0,
            "recall_mean": float(np.mean([r["recall"] for r in runs])) if runs else 0.0,
            "f1_mean": float(np.mean([r["f1"] for r in runs])) if runs else 0.0,
            "failures": sum(1 for r in runs if r["failed"]),
            "runtime_mean": float(np.mean([r["runtime_s"] for r in runs])) if runs else 0.0,
        }

    return res_summary


def run_real_data_inspection() -> Dict[str, Any]:
    manifest_info = inspect_manifest()
    texture_eval = evaluate_real_texture_pair()

    out_data = {
        "manifest_inspection": manifest_info,
        "real_texture_eval": texture_eval,
        "independent_ground_truth_exists": False,
        "ground_truth_provenance_note": (
            "No independent real lunar pairs or real ground-truth files exist on local disk. "
            "data/pairs/manifest.jsonl specifies product IDs and paths in data/processed/, "
            "but all data/processed/, data/raw/, and data/calibrated/ directories contain only .gitkeep files. "
            "The only lunar imagery available locally is data/sample_images/img1_highlands.jpg and "
            "img2_copernicus.png. The condition previously labeled 'real_crops' (now 'real_texture_synthetic_warp') "
            "is a synthetic homography warp of a single crop extracted from img1_highlands.jpg, "
            "so its ground truth is mathematically generated, not independent."
        ),
    }

    out_file = RESULTS_DIR / "real_data_check.json"
    with open(out_file, "w") as f:
        json.dump(out_data, f, indent=2)

    print(f"Real data inspection finished and saved to {out_file}")
    return out_data


if __name__ == "__main__":
    run_real_data_inspection()
