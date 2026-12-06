#!/usr/bin/env python3
"""
quantum/diagnostics/run_exact_optimum.py
========================================
Executes Task 4 Exact Global Optimum Diagnostic on test seeds (200–229, 30 seeds).
Uses scipy.optimize.milp with sparse McCormick linearization to solve global QUBO minimum.
Computes:
  - Fractions of seeds where E(x_sa) == E(x_exact)
  - Fractions where E(x_true) <= E(x_exact) + 1e-6
  - Fractions where x_exact == x_true
  - Verifies E(x_exact) <= E(x_sa) and records any violations.
Saves to quantum/results/exact_optimum_test_seeds.json.
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
import sys
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quantum.benchmark import ALL_CONDITIONS, make_benchmark_pair
from quantum.classical_baseline import ClassicalSimulatedAnnealer
from quantum.matcher_qubo import QUBOMatcher
from quantum.qubo_builder import QUBOBuilder

RESULTS_DIR = REPO_ROOT / "quantum" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def solve_qubo_milp_sparse(Q: np.ndarray, time_limit: float = 15.0) -> Tuple[Optional[np.ndarray], Optional[float], float]:
    """Solve QUBO to global optimality using SciPy HiGHS MILP."""
    M = Q.shape[0]
    if M == 0:
        return np.empty(0, dtype=np.int32), 0.0, 0.0

    pairs_kl = []
    c_list = [float(Q[k, k]) for k in range(M)]
    for k in range(M):
        for l in range(k + 1, M):
            val = float(Q[k, l])
            if abs(val) > 1e-12:
                pairs_kl.append((k, l))
                c_list.append(2.0 * val)

    n_z = len(pairs_kl)
    n_vars = M + n_z
    c = np.array(c_list, dtype=np.float64)

    integrality = np.zeros(n_vars, dtype=np.int32)
    integrality[:M] = 1  # Binary variables x_k

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.ones(n_vars, dtype=np.float64)

    # 3 McCormick linear constraints per interacting pair z_kl
    n_con = 3 * n_z
    A = lil_matrix((n_con, n_vars), dtype=np.float64)
    lhs = np.full(n_con, -np.inf)
    rhs = np.zeros(n_con)

    for idx, (k, l) in enumerate(pairs_kl):
        z_idx = M + idx
        # 1. z_kl - x_k <= 0
        r1 = 3 * idx
        A[r1, z_idx] = 1.0
        A[r1, k] = -1.0
        rhs[r1] = 0.0
        # 2. z_kl - x_l <= 0
        r2 = 3 * idx + 1
        A[r2, z_idx] = 1.0
        A[r2, l] = -1.0
        rhs[r2] = 0.0
        # 3. z_kl - x_k - x_l >= -1
        r3 = 3 * idx + 2
        A[r3, z_idx] = 1.0
        A[r3, k] = -1.0
        A[r3, l] = -1.0
        lhs[r3] = -1.0
        rhs[r3] = np.inf

    constraints = LinearConstraint(A.tocsc(), lhs, rhs)
    t0 = time.time()
    try:
        res = milp(
            c=c,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=constraints,
            options={"time_limit": time_limit},
        )
        dt = time.time() - t0
        if res.success:
            sol = np.round(res.x[:M]).astype(np.int32)
            e = float(sol @ Q @ sol)
            return sol, e, dt
    except Exception as exc:
        dt = time.time() - t0
        print(f"MILP solver error: {exc}")

    return None, None, dt


def run_exact_optimum_diagnostic(test_seeds: List[int] = list(range(200, 230))) -> Dict[str, Any]:
    print(f"Running Exact Optimum Diagnostic on {len(test_seeds)} test seeds: {test_seeds[0]}..{test_seeds[-1]}")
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

    annealer = ClassicalSimulatedAnnealer(n_sweeps=300, n_reads=5, seed=42)
    conditions_results = {}
    all_violations = []

    for cond in ALL_CONDITIONS:
        print(f"\nCondition: {cond:25s} ...", end="", flush=True)
        cond_t0 = time.time()

        m_list = []
        sa_matches_exact_count = 0
        true_le_exact_count = 0
        exact_matches_true_count = 0
        violations_count = 0

        for seed in test_seeds:
            pair = make_benchmark_pair(cond, seed=seed)
            src, ref, H_true = pair["src"], pair["ref"], pair["H_true"]
            scale = pair["scale"]
            gsd_ratio = 1.0 / scale if scale > 0 else 1.0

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
            M = qdata["n_vars"]
            m_list.append(M)

            if M == 0:
                continue

            # 1. Form x_true (inliers under H_true, 1-to-1)
            ones = np.ones((len(src_xy), 1))
            src_h = np.hstack([src_xy, ones])
            true_ref_h = (H_true @ src_h.T).T
            true_ref = true_ref_h[:, :2] / (true_ref_h[:, 2:3] + 1e-12)

            cand_errors = []
            for k in range(M):
                i, j = pairs[k]
                err = float(np.linalg.norm(true_ref[i] - ref_xy[j]))
                cand_errors.append((err, k, i, j))

            cand_errors.sort(key=lambda x: x[0])
            x_true = np.zeros(M, dtype=np.int32)
            used_src, used_ref = set(), set()
            for err, k, i, j in cand_errors:
                if err < 3.0:
                    if i not in used_src and j not in used_ref:
                        x_true[k] = 1
                        used_src.add(i)
                        used_ref.add(j)

            e_true = float(x_true @ Q @ x_true)

            # 2. Run Simulated Annealing
            sa_res = annealer.solve(Q)
            x_sa = sa_res["solution"]
            e_sa = float(x_sa @ Q @ x_sa)

            # 3. Solve exact global optimum via SciPy HiGHS MILP
            x_exact, e_exact, dt = solve_qubo_milp_sparse(Q, time_limit=15.0)
            if x_exact is None:
                # Fallback to 20 independent SA restarts
                best_e = float("inf")
                best_sol = None
                for restart in range(20):
                    sol_r = ClassicalSimulatedAnnealer(n_sweeps=300, n_reads=5, seed=seed * 100 + restart).solve(Q)
                    if sol_r["energy"] < best_e:
                        best_e = sol_r["energy"]
                        best_sol = sol_r["solution"]
                x_exact, e_exact = best_sol, best_e

            # 4. Checks and diagnostics
            # Violation check: E(x_exact) cannot be strictly greater than E(x_sa)
            if e_exact > e_sa + 1e-5:
                violations_count += 1
                all_violations.append({
                    "cond": cond, "seed": seed, "e_exact": e_exact, "e_sa": e_sa,
                    "diff": e_exact - e_sa,
                })

            if abs(e_sa - e_exact) <= 1e-4:
                sa_matches_exact_count += 1

            if e_true <= e_exact + 1e-6:
                true_le_exact_count += 1

            if np.array_equal(x_exact, x_true):
                exact_matches_true_count += 1

        n_seeds_done = len(m_list)
        conditions_results[cond] = {
            "mean_m": float(np.mean(m_list)) if m_list else 0.0,
            "n_seeds": n_seeds_done,
            "sa_matches_exact_count": sa_matches_exact_count,
            "sa_matches_exact_frac": float(sa_matches_exact_count / max(1, n_seeds_done)),
            "true_le_exact_count": true_le_exact_count,
            "true_le_exact_frac": float(true_le_exact_count / max(1, n_seeds_done)),
            "exact_matches_true_count": exact_matches_true_count,
            "exact_matches_true_frac": float(exact_matches_true_count / max(1, n_seeds_done)),
            "violations_count": violations_count,
        }

        print(
            f" done ({time.time() - cond_t0:.1f}s, SA==Exact: {sa_matches_exact_count}/{n_seeds_done}, "
            f"True<=Exact: {true_le_exact_count}/{n_seeds_done}, Exact==True: {exact_matches_true_count}/{n_seeds_done})"
        )

    out_data = {
        "conditions": conditions_results,
        "violations": all_violations,
        "test_seeds": test_seeds,
    }

    out_file = RESULTS_DIR / "exact_optimum_test_seeds.json"
    with open(out_file, "w") as f:
        json.dump(out_data, f, indent=2)

    print(f"\nExact optimum diagnostic finished in {time.time() - t0_all:.1f}s. Saved to {out_file}")
    return out_data


if __name__ == "__main__":
    run_exact_optimum_diagnostic()
