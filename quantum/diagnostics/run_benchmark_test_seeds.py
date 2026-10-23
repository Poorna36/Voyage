#!/usr/bin/env python3
"""
quantum/diagnostics/run_benchmark_test_seeds.py
===============================================
Executes Task 3 Fair Reporting on held-out test seeds (200–229, 30 seeds).
Evaluates:
  - sift_ratio_ransac
  - sift_noratio_ransac
  - candidate_ransac
  - hungarian (plain)
  - hungarian_thresholded (tau)
  - spectral_matching
  - sa_v3 (frozen parameters)
  - sa_v3_ransac
Computes matches, inliers, precision, recall, F1, median error, failures, runtime,
with 95% bootstrap CIs (1000 resamples).
Computes paired per-seed delta F1 vs baselines with 95% bootstrap CIs.
Saves to quantum/results/benchmark_test_seeds.json.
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


def bootstrap_ci(arr: np.ndarray, n_boot: int = 1000, ci: float = 95.0, seed: int = 42) -> Tuple[float, float]:
    """Compute 95% bootstrap confidence interval of the mean."""
    if len(arr) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    boot_means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    alpha = (100.0 - ci) / 2.0
    return float(np.percentile(boot_means, alpha)), float(np.percentile(boot_means, 100.0 - alpha))


def run_benchmark(test_seeds: List[int] = list(range(200, 230))) -> Dict[str, Any]:
    print(f"Running Fair Benchmark on {len(test_seeds)} test seeds: {test_seeds[0]}..{test_seeds[-1]}")
    t0_all = time.time()

    frozen_file = RESULTS_DIR / "hyperparameters_frozen.json"
    if frozen_file.exists():
        with open(frozen_file) as f:
            f_params = json.load(f).get("frozen_parameters", {})
        tau = float(f_params.get("tau", 0.70))
        pair_weight = float(f_params.get("pair_weight", 1.0))
    else:
        tau = 0.70
        pair_weight = 1.0

    print(f"Using frozen parameters: tau = {tau}, pair_weight = {pair_weight}")

    annealer = ClassicalSimulatedAnnealer(n_sweeps=250, n_reads=3, seed=42)
    h_plain = HungarianSolver(confidence_threshold=0.20, restrict_below_threshold=False)
    h_thresh = HungarianSolver(confidence_threshold=tau, restrict_below_threshold=True)
    sm_solver = SpectralMatchingSolver(conf_thresh=tau)

    summary_per_cond = {}
    paired_deltas = {}

    for cond in ALL_CONDITIONS:
        print(f"\nCondition: {cond:25s} ...", end="", flush=True)
        t_cond = time.time()

        methods = [
            "sift_ratio_ransac",
            "sift_noratio_ransac",
            "candidate_ransac",
            "hungarian_dense",
            "hungarian_thresholded",
            "spectral_matching",
            "sa_v3",
            "sa_v3_ransac",
        ]
        seed_runs = {m: [] for m in methods}

        for seed in test_seeds:
            pair = make_benchmark_pair(cond, seed=seed)
            src, ref, H_true = pair["src"], pair["ref"], pair["H_true"]
            scale = pair["scale"]
            n_possible = pair["n_possible"]
            gsd_ratio = 1.0 / scale if scale > 0 else 1.0

            # 1. SIFT baselines
            t0 = time.time()
            sr_res = sift_ransac_baseline(src, ref, ratio_thresh=0.75, n_features=50)
            t_sr = time.time() - t0
            ev_sr = eval_matches_comprehensive(sr_res["src_xy"], sr_res["ref_xy"], H_true, n_possible=n_possible)
            ev_sr["runtime_s"] = t_sr
            p_sr, r_sr = ev_sr["precision"], ev_sr["recall"]
            ev_sr["f1"] = (2.0 * p_sr * r_sr / (p_sr + r_sr)) if (p_sr + r_sr) > 0 else 0.0
            seed_runs["sift_ratio_ransac"].append(ev_sr)

            t0 = time.time()
            snr_res = sift_ransac_baseline(src, ref, ratio_thresh=1.0, n_features=50)
            t_snr = time.time() - t0
            ev_snr = eval_matches_comprehensive(snr_res["src_xy"], snr_res["ref_xy"], H_true, n_possible=n_possible)
            ev_snr["runtime_s"] = t_snr
            p_snr, r_snr = ev_snr["precision"], ev_snr["recall"]
            ev_snr["f1"] = (2.0 * p_snr * r_snr / (p_snr + r_snr)) if (p_snr + r_snr) > 0 else 0.0
            seed_runs["sift_noratio_ransac"].append(ev_snr)

            # Extract keypoints for QUBO and graph methods
            matcher = QUBOMatcher({"formulation_version": "v3", "num_keypoints": 50, "max_pairs": 60})
            kp_src, kp_ref, des_src, des_ref = matcher._extract_keypoints(src, ref, None, None)
            if len(kp_src) < 2 or len(kp_ref) < 2:
                for m in methods:
                    if m not in ("sift_ratio_ransac", "sift_noratio_ransac"):
                        seed_runs[m].append({
                            "n_matches": 0, "inliers": 0, "precision": 0.0, "recall": 0.0,
                            "median_err": float("inf"), "failed": True, "runtime_s": 0.0, "f1": 0.0,
                        })
                continue

            src_xy = np.array([k.pt for k in kp_src], dtype=np.float32)
            ref_xy = np.array([k.pt for k in kp_ref], dtype=np.float32)
            src_scales = np.array([k.size for k in kp_src], dtype=np.float32)
            ref_scales = np.array([k.size for k in kp_ref], dtype=np.float32)
            src_angles = np.array([k.angle for k in kp_src], dtype=np.float32)
            ref_angles = np.array([k.angle for k in kp_ref], dtype=np.float32)

            builder = QUBOBuilder(
                formulation_version="v3", tau=tau, pair_weight=pair_weight,
                scale_normalization=True, candidate_filter="default"
            )
            qdata = builder.build(
                src_xy, ref_xy, des_src, des_ref,
                src_scales, ref_scales, src_angles, ref_angles, gsd_ratio
            )
            Q = qdata["Q"]
            pairs = qdata["pairs"]
            unary = qdata["unary"]
            M = qdata["n_vars"]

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
                seed_runs[name].append(ev)
                return ev

            # 3. candidate_ransac
            t0 = time.time()
            all_s = np.array([src_xy[i] for i, j in pairs], dtype=np.float32) if len(pairs) > 0 else np.empty((0, 2), dtype=np.float32)
            all_r = np.array([ref_xy[j] for i, j in pairs], dtype=np.float32) if len(pairs) > 0 else np.empty((0, 2), dtype=np.float32)
            if len(all_s) >= 4:
                H_c, m_c = cv2.findHomography(all_s, all_r, cv2.RANSAC, 3.0)
                if m_c is not None:
                    in_c = m_c.ravel() == 1
                    all_s, all_r = all_s[in_c], all_r[in_c]
            t_cand = time.time() - t0
            eval_and_append("candidate_ransac", all_s, all_r, t_cand)

            # 4. plain hungarian (dense)
            t0 = time.time()
            res_hp = h_plain.solve(unary, pairs, src_xy, ref_xy)
            t_hp = time.time() - t0
            s_hp, r_hp = get_pts(res_hp["solution"])
            eval_and_append("hungarian_dense", s_hp, r_hp, t_hp)

            # 5. hungarian_thresholded
            t0 = time.time()
            res_ht = h_thresh.solve(unary, pairs, src_xy, ref_xy)
            t_ht = time.time() - t0
            s_ht, r_ht = get_pts(res_ht["solution"])
            eval_and_append("hungarian_thresholded", s_ht, r_ht, t_ht)

            # 6. spectral_matching
            t0 = time.time()
            res_sm = sm_solver.solve(unary, pairs, src_xy, ref_xy, src_scales, ref_scales, src_angles, ref_angles, gsd_ratio)
            t_sm = time.time() - t0
            s_sm, r_sm = get_pts(res_sm["solution"])
            eval_and_append("spectral_matching", s_sm, r_sm, t_sm)

            # 7. sa_v3
            t0 = time.time()
            sol_v3 = annealer.solve(Q)["solution"]
            t_sa = time.time() - t0
            s_sa, r_sa = get_pts(sol_v3)
            eval_and_append("sa_v3", s_sa, r_sa, t_sa)

            # 8. sa_v3_ransac
            t0 = time.time()
            s_sar, r_sar = s_sa.copy(), r_sa.copy()
            if len(s_sar) >= 4:
                H_sar, m_sar = cv2.findHomography(s_sar, r_sar, cv2.RANSAC, 3.0)
                if m_sar is not None:
                    in_sar = m_sar.ravel() == 1
                    s_sar, r_sar = s_sar[in_sar], r_sar[in_sar]
            t_sar = t_sa + (time.time() - t0)
            eval_and_append("sa_v3_ransac", s_sar, r_sar, t_sar)

        # Aggregate metrics & compute bootstrap CIs
        cond_dict = {}
        for m in methods:
            runs = seed_runs[m]
            matches = np.array([r["n_matches"] for r in runs], dtype=np.float64)
            inliers = np.array([r["inliers"] for r in runs], dtype=np.float64)
            precs = np.array([r["precision"] for r in runs], dtype=np.float64)
            recs = np.array([r["recall"] for r in runs], dtype=np.float64)
            f1s = np.array([r["f1"] for r in runs], dtype=np.float64)
            rts = np.array([r["runtime_s"] for r in runs], dtype=np.float64)
            meds = [r["median_err"] for r in runs if r["median_err"] != float("inf")]
            fails = sum(1 for r in runs if r["failed"])

            cond_dict[m] = {
                "matches_mean": float(np.mean(matches)),
                "matches_std": float(np.std(matches)),
                "inliers_mean": float(np.mean(inliers)),
                "inliers_std": float(np.std(inliers)),
                "precision_mean": float(np.mean(precs)),
                "precision_std": float(np.std(precs)),
                "precision_ci": bootstrap_ci(precs),
                "recall_mean": float(np.mean(recs)),
                "recall_std": float(np.std(recs)),
                "recall_ci": bootstrap_ci(recs),
                "f1_mean": float(np.mean(f1s)),
                "f1_std": float(np.std(f1s)),
                "f1_ci": bootstrap_ci(f1s),
                "med_err_mean": float(np.mean(meds)) if meds else float("inf"),
                "failures": fails,
                "runtime_mean": float(np.mean(rts)),
                "f1_per_seed": [float(x) for x in f1s],
            }

        summary_per_cond[cond] = cond_dict

        # Paired delta F1 vs baselines
        paired_dict = {}
        f1_sa = np.array([r["f1"] for r in seed_runs["sa_v3"]], dtype=np.float64)
        for base in ["sift_ratio_ransac", "sift_noratio_ransac", "candidate_ransac", "hungarian_dense", "hungarian_thresholded"]:
            f1_b = np.array([r["f1"] for r in seed_runs[base]], dtype=np.float64)
            delta = f1_sa - f1_b
            ci_low, ci_high = bootstrap_ci(delta)
            paired_dict[base] = {
                "mean_delta": float(np.mean(delta)),
                "ci_low": ci_low,
                "ci_high": ci_high,
            }
        paired_deltas[cond] = paired_dict

        print(f" done ({time.time() - t_cond:.1f}s, sa_v3 F1={cond_dict['sa_v3']['f1_mean']*100:.1f}%)")

    benchmark_data = {
        "summary": summary_per_cond,
        "paired_deltas": paired_deltas,
        "frozen_parameters": {"tau": tau, "pair_weight": pair_weight},
        "test_seeds": test_seeds,
    }

    out_file = RESULTS_DIR / "benchmark_test_seeds.json"
    with open(out_file, "w") as f:
        json.dump(benchmark_data, f, indent=2)

    print(f"\nFair reporting benchmark finished in {time.time() - t0_all:.1f}s. Saved to {out_file}")
    return benchmark_data


if __name__ == "__main__":
    run_benchmark()
