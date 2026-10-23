#!/usr/bin/env python3
"""
quantum/diagnostics/run_attribution.py
======================================
Executes Task 2 Attribution Controls on held-out test seeds (200–229, 30 seeds).
Compares:
  - hungarian (plain)
  - hungarian_thresholded (affinity >= tau)
  - v3_unary_only (shifted unary + at-most-one, pairwise=0)
  - v3_dist_only (shifted unary + at-most-one + dist ratio)
  - v3_angle_only (shifted unary + at-most-one + rel angle)
  - sa_v3 (full v3: distance ratio + relative angle)
  - hungarian_thresholded_ransac
  - sa_v3_ransac
Across all 12 conditions for both candidate_filter="default" and "mnn_only".
Saves results to quantum/results/attribution_test_seeds.json.
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
import sys
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quantum.benchmark import ALL_CONDITIONS, eval_matches_comprehensive, make_benchmark_pair
from quantum.classical_baseline import ClassicalSimulatedAnnealer, HungarianSolver
from quantum.matcher_qubo import QUBOMatcher
from quantum.qubo_builder import QUBOBuilder

RESULTS_DIR = REPO_ROOT / "quantum" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_attribution(test_seeds: List[int] = list(range(200, 230))) -> Dict[str, Any]:
    print(f"Running Attribution Controls on {len(test_seeds)} held-out test seeds: {test_seeds[0]}..{test_seeds[-1]}")
    t0_all = time.time()

    # Load frozen hyperparameters
    frozen_file = RESULTS_DIR / "hyperparameters_frozen.json"
    if frozen_file.exists():
        with open(frozen_file) as f:
            f_params = json.load(f).get("frozen_parameters", {})
        tau = float(f_params.get("tau", 0.50))
        pair_weight = float(f_params.get("pair_weight", 1.0))
    else:
        tau = 0.50
        pair_weight = 1.0

    print(f"Using frozen parameters: tau = {tau}, pair_weight = {pair_weight}")

    annealer = ClassicalSimulatedAnnealer(n_sweeps=250, n_reads=3, seed=42)
    h_plain = HungarianSolver(confidence_threshold=0.20, restrict_below_threshold=False)
    h_thresh = HungarianSolver(confidence_threshold=tau, restrict_below_threshold=True)

    results = {"default": {}, "mnn_only": {}}

    for mode in ["default", "mnn_only"]:
        print(f"\n==================== Candidate Filter: {mode} ====================")
        matcher = QUBOMatcher({
            "formulation_version": "v3",
            "candidate_filter": mode,
            "num_keypoints": 50,
            "max_pairs": 60,
        })

        mode_results = {}

        for cond in ALL_CONDITIONS:
            print(f"  Condition: {cond:25s} ...", end="", flush=True)
            cond_t0 = time.time()

            methods = [
                "hungarian_dense",
                "hungarian_thresholded",
                "v3_unary_only",
                "v3_dist_only",
                "v3_angle_only",
                "sa_v3",
                "hungarian_thresholded_ransac",
                "sa_v3_ransac",
            ]
            accum = {m: [] for m in methods}

            for seed in test_seeds:
                pair = make_benchmark_pair(cond, seed=seed)
                src, ref, H_true = pair["src"], pair["ref"], pair["H_true"]
                scale = pair["scale"]
                n_possible = pair["n_possible"]
                gsd_ratio = 1.0 / scale if scale > 0 else 1.0

                kp_src, kp_ref, des_src, des_ref = matcher._extract_keypoints(src, ref, None, None)
                if len(kp_src) < 2 or len(kp_ref) < 2:
                    continue

                src_xy = np.array([k.pt for k in kp_src], dtype=np.float32)
                ref_xy = np.array([k.pt for k in kp_ref], dtype=np.float32)
                src_scales = np.array([k.size for k in kp_src], dtype=np.float32)
                ref_scales = np.array([k.size for k in kp_ref], dtype=np.float32)
                src_angles = np.array([k.angle for k in kp_src], dtype=np.float32)
                ref_angles = np.array([k.angle for k in kp_ref], dtype=np.float32)

                # Builders for each ablation
                b_unary = QUBOBuilder(formulation_version="v3", tau=tau, pair_weight=0.0, candidate_filter=mode)
                b_dist = QUBOBuilder(formulation_version="v3", tau=tau, pair_weight=pair_weight, use_dist_ratio=True, use_angle=False, candidate_filter=mode)
                b_angle = QUBOBuilder(formulation_version="v3", tau=tau, pair_weight=pair_weight, use_dist_ratio=False, use_angle=True, candidate_filter=mode)
                b_full = QUBOBuilder(formulation_version="v3", tau=tau, pair_weight=pair_weight, use_dist_ratio=True, use_angle=True, candidate_filter=mode)

                q_unary = b_unary.build(src_xy, ref_xy, des_src, des_ref, src_scales, ref_scales, src_angles, ref_angles, gsd_ratio)
                q_dist = b_dist.build(src_xy, ref_xy, des_src, des_ref, src_scales, ref_scales, src_angles, ref_angles, gsd_ratio)
                q_angle = b_angle.build(src_xy, ref_xy, des_src, des_ref, src_scales, ref_scales, src_angles, ref_angles, gsd_ratio)
                q_full = b_full.build(src_xy, ref_xy, des_src, des_ref, src_scales, ref_scales, src_angles, ref_angles, gsd_ratio)

                unary_mat = q_full["unary"]
                pairs = q_full["pairs"]
                M = q_full["n_vars"]

                def get_pts(solution):
                    sel = np.where(solution == 1)[0]
                    if len(sel) == 0:
                        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
                    p_sel = [pairs[k] for k in sel]
                    s_pts = np.array([src_xy[i] for i, j in p_sel], dtype=np.float32)
                    r_pts = np.array([ref_xy[j] for i, j in p_sel], dtype=np.float32)
                    return s_pts, r_pts

                def eval_pts(s_pts, r_pts):
                    ev = eval_matches_comprehensive(s_pts, r_pts, H_true, size=256, thr=3.0, n_possible=n_possible)
                    p, r = ev["precision"], ev["recall"]
                    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
                    ev["f1"] = f1
                    return ev

                def apply_ransac(s_pts, r_pts):
                    if len(s_pts) < 4:
                        return s_pts, r_pts
                    H_est, mask = cv2.findHomography(s_pts, r_pts, cv2.RANSAC, 3.0)
                    if mask is not None:
                        in_m = mask.ravel() == 1
                        return s_pts[in_m], r_pts[in_m]
                    return s_pts, r_pts

                # 1. Plain Hungarian (Dense)
                res_hp = h_plain.solve(unary_mat, pairs, src_xy, ref_xy)
                s_hp, r_hp = get_pts(res_hp["solution"])
                accum["hungarian_dense"].append(eval_pts(s_hp, r_hp))

                # 2. Hungarian Thresholded
                res_ht = h_thresh.solve(unary_mat, pairs, src_xy, ref_xy)
                s_ht, r_ht = get_pts(res_ht["solution"])
                accum["hungarian_thresholded"].append(eval_pts(s_ht, r_ht))

                # 3. v3 Unary Only
                sol_uo = annealer.solve(q_unary["Q"])["solution"]
                s_uo, r_uo = get_pts(sol_uo)
                accum["v3_unary_only"].append(eval_pts(s_uo, r_uo))

                # 4. v3 + Dist Ratio
                sol_dr = annealer.solve(q_dist["Q"])["solution"]
                s_dr, r_dr = get_pts(sol_dr)
                accum["v3_dist_only"].append(eval_pts(s_dr, r_dr))

                # 5. v3 + Rel Angle
                sol_ra = annealer.solve(q_angle["Q"])["solution"]
                s_ra, r_ra = get_pts(sol_ra)
                accum["v3_angle_only"].append(eval_pts(s_ra, r_ra))

                # 6. Full sa_v3
                sol_fv = annealer.solve(q_full["Q"])["solution"]
                s_fv, r_fv = get_pts(sol_fv)
                accum["sa_v3"].append(eval_pts(s_fv, r_fv))

                # 7. Hungarian Thresholded + RANSAC
                s_ht_r, r_ht_r = apply_ransac(s_ht, r_ht)
                accum["hungarian_thresholded_ransac"].append(eval_pts(s_ht_r, r_ht_r))

                # 8. sa_v3 + RANSAC
                s_fv_r, r_fv_r = apply_ransac(s_fv, r_fv)
                accum["sa_v3_ransac"].append(eval_pts(s_fv_r, r_fv_r))

            # Aggregate per condition
            cond_summary = {}
            for m in methods:
                run_list = accum[m]
                f1s = [r["f1"] for r in run_list]
                precs = [r["precision"] for r in run_list]
                recs = [r["recall"] for r in run_list]
                inls = [r["inliers"] for r in run_list]
                fails = sum(1 for r in run_list if r["failed"])
                cond_summary[m] = {
                    "mean_f1": float(np.mean(f1s)) if f1s else 0.0,
                    "std_f1": float(np.std(f1s)) if f1s else 0.0,
                    "mean_precision": float(np.mean(precs)) if precs else 0.0,
                    "mean_recall": float(np.mean(recs)) if recs else 0.0,
                    "mean_inliers": float(np.mean(inls)) if inls else 0.0,
                    "failures": fails,
                    "n_seeds": len(run_list),
                }

            mode_results[cond] = cond_summary
            print(f" done ({time.time() - cond_t0:.1f}s, sa_v3 F1={cond_summary['sa_v3']['mean_f1']*100:.1f}%)")

        results[mode] = mode_results

    out_file = RESULTS_DIR / "attribution_test_seeds.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nAttribution diagnostic finished in {time.time() - t0_all:.1f}s. Saved to {out_file}")
    return results


if __name__ == "__main__":
    run_attribution()
