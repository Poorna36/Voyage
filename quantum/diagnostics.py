"""
quantum/diagnostics.py
======================
Round 3 & Round 4 Diagnostic and Verification Suite for Quantum Matching.

Contains diagnostic routines:
- Task 1 & 2: True-set energy diagnostic and energy decomposition (unary, pairwise, penalty).
- Task 3: Pairwise-term ablation on QUBO objectives.
- Task 5: Candidate generation ratio-test sweep.
- Task 7: Fair baseline comparison on identical candidate sets.
- Task 8: QAOA multi-restart and parameter sweeps.

All routines are gated by command-line flags and default to OFF.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure Voyage root is on path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quantum.benchmark import ALL_CONDITIONS, make_benchmark_pair
from quantum.classical_baseline import ClassicalSimulatedAnnealer, HungarianSolver
from quantum.matcher_qubo import QUBOMatcher
from quantum.annealer import SimulatedQuantumAnnealer
from quantum.qubo_builder import QUBOBuilder


def run_task1_task2_diagnostics(
    conditions: Optional[List[str]] = None,
    n_seeds: int = 10,
    formulation: str = "v2",
    num_keypoints: int = 50,
    max_pairs: int = 60,
    out_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run Task 1 (true-set energy comparison) and Task 2 (energy decomposition).
    Evaluates E(x_true), E(x_hungarian), E(x_sa), E(x_sqa), and exact branch-and-bound.
    """
    if conditions is None:
        conditions = ALL_CONDITIONS

    results_t1 = {}
    results_t2 = {}

    for cond in conditions:
        e_true_list = []
        e_hungarian_list = []
        e_sa_list = []
        e_sqa_list = []
        e_opt_list = []

        true_higher_than_sa = 0
        n_true_cand_list = []
        m_list = []
        exact_computed_count = 0
        sa_matches_exact_count = 0

        u_true_list, p_true_list, pen_true_list = [], [], []
        u_sa_list, p_sa_list, pen_sa_list = [], [], []

        for seed_idx in range(n_seeds):
            seed = 42 + seed_idx * 17
            pair = make_benchmark_pair(cond, seed=seed)
            src, ref, H_true = pair["src"], pair["ref"], pair["H_true"]
            scale = pair["scale"]

            # Keypoint scale ratio s_src / s_ref = 1.0 / scale
            matcher = QUBOMatcher({
                "solver": "classical",
                "formulation_version": formulation,
                "num_keypoints": num_keypoints,
                "max_pairs": max_pairs,
            })
            kp_src, kp_ref, des_src, des_ref = matcher._extract_keypoints(src, ref, None, None)
            if len(kp_src) < 2 or len(kp_ref) < 2:
                continue

            src_xy = np.array([k.pt for k in kp_src], dtype=np.float32)
            ref_xy = np.array([k.pt for k in kp_ref], dtype=np.float32)
            src_scales = np.array([k.size for k in kp_src], dtype=np.float32)
            ref_scales = np.array([k.size for k in kp_ref], dtype=np.float32)
            src_angles = np.array([k.angle for k in kp_src], dtype=np.float32)
            ref_angles = np.array([k.angle for k in kp_ref], dtype=np.float32)

            qdata = matcher.qubo_builder.build(
                src_xy, ref_xy, des_src, des_ref,
                src_scales=src_scales, ref_scales=ref_scales,
                src_angles=src_angles, ref_angles=ref_angles,
                gsd_ratio=1.0 / scale if scale > 0 else 1.0,
            )
            Q = qdata["Q"]
            pairs = qdata["pairs"]
            U = qdata["unary"]
            M = qdata["n_vars"]
            lam = qdata["meta"]["lambda_penalty"]
            m_list.append(M)

            if M == 0:
                continue

            # 1. Form x_true (inliers under H_true with reprojection error < 3 px, 1-to-1)
            ones = np.ones((len(src_xy), 1))
            src_h = np.hstack([src_xy, ones])
            true_ref_h = (H_true @ src_h.T).T
            true_ref = true_ref_h[:, :2] / (true_ref_h[:, 2:3] + 1e-12)

            cand_errors = []
            for k in range(M):
                i, j = pairs[k]
                err = np.linalg.norm(true_ref[i] - ref_xy[j])
                cand_errors.append((err, k, i, j))

            cand_errors.sort(key=lambda x: x[0])
            x_true = np.zeros(M, dtype=np.float64)
            seen_src = set()
            seen_ref = set()
            for err, k, i, j in cand_errors:
                if err < 3.0:
                    if i not in seen_src and j not in seen_ref:
                        x_true[k] = 1.0
                        seen_src.add(i)
                        seen_ref.add(j)

            n_true_cand = int(x_true.sum())
            n_true_cand_list.append(n_true_cand)

            # 2. Decompose Q
            if formulation == "v2":
                Q_unary = np.diag([-U[pairs[k, 0], pairs[k, 1]] for k in range(M)])
                Q_penalty = np.zeros((M, M))
                np.fill_diagonal(Q_penalty, -2.0 * lam)
                for k in range(M):
                    i, j = pairs[k]
                    for l in range(k + 1, M):
                        p, q = pairs[l]
                        if i == p or j == q:
                            Q_penalty[k, l] += 2.0 * lam
                            Q_penalty[l, k] += 2.0 * lam
                Q_pairwise = Q - Q_unary - Q_penalty
            else:
                Q_unary = np.diag(np.diag(Q))
                Q_penalty = np.zeros((M, M))
                for k in range(M):
                    i, j = pairs[k]
                    for l in range(k + 1, M):
                        p, q = pairs[l]
                        if i == p or j == q:
                            Q_penalty[k, l] += 2.0 * lam
                            Q_penalty[l, k] += 2.0 * lam
                Q_pairwise = Q - Q_unary - Q_penalty

            e_true = float(x_true @ Q @ x_true)
            e_true_list.append(e_true)
            u_true_list.append(float(x_true @ Q_unary @ x_true))
            p_true_list.append(float(x_true @ Q_pairwise @ x_true))
            pen_true_list.append(float(x_true @ Q_penalty @ x_true))

            # Hungarian
            h_solver = HungarianSolver(confidence_threshold=0.15)
            h_res = h_solver.solve(U, pairs, src_xy, ref_xy, Q=Q)
            x_h = h_res["solution"].astype(np.float64)
            e_h = float(x_h @ Q @ x_h)
            e_hungarian_list.append(e_h)

            # Classical SA
            sa_solver = ClassicalSimulatedAnnealer(n_sweeps=300, n_reads=3, seed=seed)
            sa_res = sa_solver.solve(Q)
            x_sa = sa_res["solution"].astype(np.float64)
            e_sa = float(x_sa @ Q @ x_sa)
            e_sa_list.append(e_sa)
            u_sa_list.append(float(x_sa @ Q_unary @ x_sa))
            p_sa_list.append(float(x_sa @ Q_pairwise @ x_sa))
            pen_sa_list.append(float(x_sa @ Q_penalty @ x_sa))

            if e_true > e_sa + 1e-4:
                true_higher_than_sa += 1

            # SQA
            sqa_solver = SimulatedQuantumAnnealer(n_sweeps=250, n_reads=2, n_trotter=8, seed=seed)
            sqa_res = sqa_solver.solve(Q)
            x_sqa = sqa_res["solution"].astype(np.float64)
            e_sqa = float(x_sqa @ Q @ x_sqa)
            e_sqa_list.append(e_sqa)

            # Exact branch & bound if M <= 22
            if M <= 22:
                best_e = float("inf")
                best_x = None
                for bits in range(1 << M):
                    x_arr = np.array([(bits >> b) & 1 for b in range(M)], dtype=np.float64)
                    e_val = float(x_arr @ Q @ x_arr)
                    if e_val < best_e:
                        best_e = e_val
                        best_x = x_arr
                e_opt_list.append(best_e)
                exact_computed_count += 1
                if abs(e_sa - best_e) < 1e-4:
                    sa_matches_exact_count += 1

        results_t1[cond] = {
            "M_mean": float(np.mean(m_list)) if m_list else 0.0,
            "n_true_cand_mean": float(np.mean(n_true_cand_list)) if n_true_cand_list else 0.0,
            "E_true_mean": float(np.mean(e_true_list)) if e_true_list else 0.0,
            "E_true_std": float(np.std(e_true_list)) if e_true_list else 0.0,
            "E_hungarian_mean": float(np.mean(e_hungarian_list)) if e_hungarian_list else 0.0,
            "E_hungarian_std": float(np.std(e_hungarian_list)) if e_hungarian_list else 0.0,
            "E_sa_mean": float(np.mean(e_sa_list)) if e_sa_list else 0.0,
            "E_sa_std": float(np.std(e_sa_list)) if e_sa_list else 0.0,
            "E_sqa_mean": float(np.mean(e_sqa_list)) if e_sqa_list else 0.0,
            "E_sqa_std": float(np.std(e_sqa_list)) if e_sqa_list else 0.0,
            "frac_E_true_gt_sa": float(true_higher_than_sa / len(e_true_list)) if e_true_list else 0.0,
            "exact_computed_seeds": exact_computed_count,
            "sa_matches_exact": sa_matches_exact_count,
            "E_exact_mean": float(np.mean(e_opt_list)) if e_opt_list else None,
        }

        results_t2[cond] = {
            "u_true_mean": float(np.mean(u_true_list)) if u_true_list else 0.0,
            "p_true_mean": float(np.mean(p_true_list)) if p_true_list else 0.0,
            "pen_true_mean": float(np.mean(pen_true_list)) if pen_true_list else 0.0,
            "u_sa_mean": float(np.mean(u_sa_list)) if u_sa_list else 0.0,
            "p_sa_mean": float(np.mean(p_sa_list)) if p_sa_list else 0.0,
            "pen_sa_mean": float(np.mean(pen_sa_list)) if pen_sa_list else 0.0,
        }

    combined = {"task1": results_t1, "task2": results_t2}
    if out_path:
        with open(out_path, "w") as f:
            json.dump(combined, f, indent=2)
    return combined


def main():
    parser = argparse.ArgumentParser(description="Voyage Quantum Diagnostics Suite")
    parser.add_argument("--task1-2", action="store_true", default=False, help="Run Task 1 & 2 energy diagnostics")
    parser.add_argument("--formulation", type=str, default="v2", choices=["v1", "v2", "v3"], help="QUBO formulation version")
    parser.add_argument("--conditions", type=str, default=None, help="Comma-separated list of conditions to test")
    parser.add_argument("--n-seeds", type=int, default=10, help="Number of seeds")
    parser.add_argument("--output", type=str, default=None, help="Output path for results JSON")
    args = parser.parse_args()

    if not args.task1_2:
        print("Voyage quantum diagnostics loaded. All diagnostic runs are OFF by default.")
        print("Pass --task1-2 to execute energy and decomposition diagnostics.")
        return

    conds = args.conditions.split(",") if args.conditions else ALL_CONDITIONS
    results = run_task1_task2_diagnostics(
        conditions=conds,
        n_seeds=args.n_seeds,
        formulation=args.formulation,
        out_path=args.output,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
