#!/usr/bin/env python3
"""
quantum/diagnostics/tune_hyperparameters.py
===========================================
Executes systematic hyperparameter tuning strictly on tuning seeds (100–109).
Evaluates grid over tau (fixed values and percentiles) and pairwise weight.
Freezes the optimal parameter configuration to quantum/results/hyperparameters_frozen.json.
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Ensure Voyage repo root is on path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
import sys
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quantum.benchmark import ALL_CONDITIONS, eval_matches_comprehensive, make_benchmark_pair
from quantum.classical_baseline import ClassicalSimulatedAnnealer
from quantum.matcher_qubo import QUBOMatcher
from quantum.qubo_builder import QUBOBuilder

RESULTS_DIR = REPO_ROOT / "quantum" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_tuning_grid(tuning_seeds: List[int] = list(range(100, 110))) -> Dict[str, Any]:
    print(f"Running hyperparameter grid on {len(tuning_seeds)} tuning seeds: {tuning_seeds}")
    t_start = time.time()

    # Pre-extract benchmark pairs & keypoints to ensure maximum speed and consistency
    cached_data = []
    matcher = QUBOMatcher({"formulation_version": "v3", "num_keypoints": 50, "max_pairs": 60})

    for cond in ALL_CONDITIONS:
        for seed in tuning_seeds:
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

            cached_data.append({
                "cond": cond,
                "seed": seed,
                "src_xy": src_xy,
                "ref_xy": ref_xy,
                "des_src": des_src,
                "des_ref": des_ref,
                "src_scales": src_scales,
                "ref_scales": ref_scales,
                "src_angles": src_angles,
                "ref_angles": ref_angles,
                "gsd_ratio": gsd_ratio,
                "H_true": H_true,
                "n_possible": n_possible,
            })

    print(f"Cached {len(cached_data)} test instances across 12 conditions.")

    # Define grid points
    fixed_taus = [0.30, 0.40, 0.50, 0.60, 0.70]
    percentile_taus = [50, 60, 70]
    pair_weights = [0.5, 1.0, 2.0]

    configs = []
    for tau in fixed_taus:
        for pw in pair_weights:
            configs.append({
                "name": f"fixed_tau_{tau:.2f}_pw_{pw:.1f}",
                "tau_mode": "fixed",
                "tau_val": tau,
                "pair_weight": pw,
            })
    for pct in percentile_taus:
        for pw in pair_weights:
            configs.append({
                "name": f"pct_tau_{pct}th_pw_{pw:.1f}",
                "tau_mode": "percentile",
                "tau_val": pct,
                "pair_weight": pw,
            })

    solver = ClassicalSimulatedAnnealer(n_sweeps=150, n_reads=2, seed=42)

    sweep_results = []
    best_config = None
    best_f1 = -1.0

    for cfg in configs:
        f1_list, prec_list, rec_list, inl_list = [], [], [], []
        fail_count = 0

        for item in cached_data:
            # Build QUBO with this configuration
            # If percentile mode, compute tau from candidate unary affinities
            if cfg["tau_mode"] == "percentile":
                # Compute affinity matrix first to get candidate percentile
                sd = item["des_src"] / (np.linalg.norm(item["des_src"], axis=1, keepdims=True) + 1e-9)
                rd = item["des_ref"] / (np.linalg.norm(item["des_ref"], axis=1, keepdims=True) + 1e-9)
                sim = np.clip(sd @ rd.T, 0.0, 1.0)
                # Percentile across all positive affinities
                pos_sim = sim[sim > 0.10]
                tau = float(np.percentile(pos_sim, cfg["tau_val"])) if len(pos_sim) > 0 else 0.50
            else:
                tau = float(cfg["tau_val"])

            builder = QUBOBuilder(
                formulation_version="v3",
                tau=tau,
                pair_weight=cfg["pair_weight"],
                scale_normalization=True,
                dynamic_lambda=True,
                lambda_margin=1.25,
                candidate_filter="default",
            )

            qdata = builder.build(
                item["src_xy"], item["ref_xy"], item["des_src"], item["des_ref"],
                src_scales=item["src_scales"], ref_scales=item["ref_scales"],
                src_angles=item["src_angles"], ref_angles=item["ref_angles"],
                gsd_ratio=item["gsd_ratio"],
            )

            Q = qdata["Q"]
            pairs = qdata["pairs"]
            M = qdata["n_vars"]

            if M == 0:
                f1_list.append(0.0)
                prec_list.append(0.0)
                rec_list.append(0.0)
                inl_list.append(0)
                fail_count += 1
                continue

            sol_res = solver.solve(Q)
            sol = sol_res["solution"]

            selected_idx = np.where(sol == 1)[0]
            if len(selected_idx) == 0:
                f1_list.append(0.0)
                prec_list.append(0.0)
                rec_list.append(0.0)
                inl_list.append(0)
                fail_count += 1
                continue

            match_pairs = [pairs[k] for k in selected_idx]
            src_pts = np.array([item["src_xy"][i] for i, j in match_pairs], dtype=np.float32)
            ref_pts = np.array([item["ref_xy"][j] for i, j in match_pairs], dtype=np.float32)

            ev = eval_matches_comprehensive(
                src_pts, ref_pts, item["H_true"], size=256, thr=3.0, n_possible=item["n_possible"]
            )
            p = ev["precision"]
            r = ev["recall"]
            f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0

            f1_list.append(f1)
            prec_list.append(p)
            rec_list.append(r)
            inl_list.append(ev["inliers"])
            if ev["failed"]:
                fail_count += 1

        mean_f1 = float(np.mean(f1_list))
        mean_p = float(np.mean(prec_list))
        mean_r = float(np.mean(rec_list))
        mean_inl = float(np.mean(inl_list))

        res_row = {
            "name": cfg["name"],
            "tau_mode": cfg["tau_mode"],
            "tau_val": cfg["tau_val"],
            "pair_weight": cfg["pair_weight"],
            "mean_f1": mean_f1,
            "mean_precision": mean_p,
            "mean_recall": mean_r,
            "mean_inliers": mean_inl,
            "total_failures": fail_count,
        }
        sweep_results.append(res_row)

        if mean_f1 > best_f1:
            best_f1 = mean_f1
            best_config = res_row

    # Sort results by mean F1 descending
    sweep_results.sort(key=lambda x: x["mean_f1"], reverse=True)

    print(f"Optimal configuration selected: {best_config['name']} with Mean F1 = {best_config['mean_f1']*100.0:.2f}%")
    print(f"Total tuning time: {time.time() - t_start:.2f}s")

    frozen_dict = {
        "frozen_parameters": {
            "tau": best_config["tau_val"] if best_config["tau_mode"] == "fixed" else 0.50,
            "tau_mode": best_config["tau_mode"],
            "pair_weight": best_config["pair_weight"],
            "scale_normalization": True,
            "dynamic_lambda": True,
            "lambda_margin": 1.25,
            "candidate_filter": "default",
            "tuning_seeds": tuning_seeds,
            "selection_metric": "mean_f1_over_12_conditions",
            "optimal_mean_f1": best_config["mean_f1"],
        },
        "sweep_summary": sweep_results,
    }

    out_file = RESULTS_DIR / "hyperparameters_frozen.json"
    with open(out_file, "w") as f:
        json.dump(frozen_dict, f, indent=2)

    print(f"Frozen parameters saved to {out_file}")
    return frozen_dict


if __name__ == "__main__":
    run_tuning_grid()
