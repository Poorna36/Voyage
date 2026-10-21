#!/usr/bin/env python3
"""
quantum/diagnostics/run_round6_diagnostics.py
=============================================
Round 6 Diagnostic and Verification Harness:
1. Hungarian Baseline Analysis & maxweight_matching vs v3_unary_only (Seeds 200–229)
2. v3_unary_only vs sa_v3 paired per-seed delta-F1 with 95% bootstrap CI (Seeds 200–229, default & mnn_only)
3. SIFT Baseline analysis: budget-capped (50 kp) vs default (unlimited kp) across conditions
4. Low-Inlier Regime on 100 fresh seeds (300–399): sa_v3_ransac vs candidate_ransac
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
import sys
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quantum.benchmark import ALL_CONDITIONS, eval_matches_comprehensive, make_benchmark_pair
from quantum.classical_baseline import (
    ClassicalSimulatedAnnealer,
    HungarianSolver,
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


def solve_maxweight_matching(
    pairs: np.ndarray,
    affinities: np.ndarray,
    tau: float,
    N_s: int,
    N_r: int,
) -> np.ndarray:
    """
    Solves Maximum-Weight Bipartite Matching on candidate edges with profit w_k = a_k - tau.
    Allows unmatched nodes by embedding into an augmented (N_s + N_r) x (N_r + N_s) cost matrix.
    Edges with w_k <= 0 are left unmatched (zero cost).
    """
    profit = np.zeros((N_s, N_r), dtype=np.float64)
    for k, (i, j) in enumerate(pairs):
        p = float(affinities[k]) - tau
        if p > 0:
            profit[i, j] = max(profit[i, j], p)

    # Augmented matrix:
    # [ -profit   0 ]
    # [    0      0 ]
    C = np.zeros((N_s + N_r, N_r + N_s), dtype=np.float64)
    C[:N_s, :N_r] = -profit
    row_ind, col_ind = linear_sum_assignment(C)

    selected_pairs = set()
    for r, c in zip(row_ind, col_ind):
        if r < N_s and c < N_r and profit[r, c] > 0:
            selected_pairs.add((int(r), int(c)))

    sol = np.zeros(len(pairs), dtype=np.int32)
    for k, (i, j) in enumerate(pairs):
        if (int(i), int(j)) in selected_pairs and (float(affinities[k]) - tau) > 0:
            sol[k] = 1
    return sol


# ─────────────────────────────────────────────────────────────────────────────
# Task 1: Hungarian Regression & maxweight_matching vs v3_unary_only
# ─────────────────────────────────────────────────────────────────────────────

def run_task1_maxweight_diagnostic(test_seeds: List[int] = list(range(200, 230))) -> Dict[str, Any]:
    print("\n" + "="*80)
    print("TASK 1: Max-Weight Matching vs. v3_unary_only Diagnostic (Seeds 200–229)")
    print("="*80)
    tau = 0.70
    annealer = ClassicalSimulatedAnnealer(n_sweeps=300, n_reads=5, seed=42)

    task1_summary = {}
    total_instances = 0
    total_matching = 0

    for cond in ALL_CONDITIONS:
        cond_matches = 0
        energy_matches = 0
        diffs = []

        for seed in test_seeds:
            pair = make_benchmark_pair(cond, seed=seed)
            scale = pair["scale"]
            gsd_ratio = 1.0 / scale if scale > 0 else 1.0

            matcher = QUBOMatcher({"formulation_version": "v3", "num_keypoints": 50, "max_pairs": 60})
            kp_s, kp_r, d_s, d_r = matcher._extract_keypoints(pair["src"], pair["ref"], None, None)
            if len(kp_s) < 2 or len(kp_r) < 2:
                continue

            s_xy = np.array([k.pt for k in kp_s], dtype=np.float32)
            r_xy = np.array([k.pt for k in kp_r], dtype=np.float32)
            s_scales = np.array([k.size for k in kp_s], dtype=np.float32)
            r_scales = np.array([k.size for k in kp_r], dtype=np.float32)
            s_angles = np.array([k.angle for k in kp_s], dtype=np.float32)
            r_angles = np.array([k.angle for k in kp_r], dtype=np.float32)

            b_unary = QUBOBuilder(formulation_version="v3", tau=tau, pair_weight=0.0, candidate_filter="default")
            qd = b_unary.build(s_xy, r_xy, d_s, d_r, s_scales, r_scales, s_angles, r_angles, gsd_ratio)
            Q = qd["Q"]
            pairs = qd["pairs"]
            M = qd["n_vars"]

            if M == 0:
                continue

            affinities = np.array([qd["unary"][i, j] for i, j in pairs], dtype=np.float64)

            # 1. maxweight_matching
            sol_mw = solve_maxweight_matching(pairs, affinities, tau, len(kp_s), len(kp_r))
            e_mw = float(sol_mw @ Q @ sol_mw)

            # 2. v3_unary_only via annealer
            sol_unary = annealer.solve(Q)["solution"]
            e_unary = float(sol_unary @ Q @ sol_unary)

            is_equal = np.array_equal(sol_mw, sol_unary)
            is_energy_equal = abs(e_mw - e_unary) < 1e-4

            if is_equal:
                cond_matches += 1
            if is_energy_equal:
                energy_matches += 1
            diffs.append(abs(e_mw - e_unary))

        total_instances += len(test_seeds)
        total_matching += cond_matches
        frac_exact = cond_matches / len(test_seeds)
        frac_energy = energy_matches / len(test_seeds)

        task1_summary[cond] = {
            "exact_vector_match_fraction": frac_exact,
            "exact_energy_match_fraction": frac_energy,
            "max_energy_diff": float(np.max(diffs)) if diffs else 0.0,
            "matches_count": f"{cond_matches}/{len(test_seeds)}",
        }
        print(f"  {cond:25s}: vector agreement = {cond_matches:2d}/{len(test_seeds):2d} ({frac_exact*100:5.1f}%), energy agreement = {energy_matches:2d}/{len(test_seeds):2d} ({frac_energy*100:5.1f}%)")

    print(f"\nTotal exact agreement: {total_matching}/{total_instances} ({total_matching/total_instances*100:.2f}%)")
    return task1_summary


# ─────────────────────────────────────────────────────────────────────────────
# Task 2: v3_unary_only vs sa_v3 per condition and filter
# ─────────────────────────────────────────────────────────────────────────────

def run_task2_unary_vs_sav3(test_seeds: List[int] = list(range(200, 230))) -> Dict[str, Any]:
    print("\n" + "="*80)
    print("TASK 2: v3_unary_only vs sa_v3 Paired Evaluation (Seeds 200–229)")
    print("="*80)
    tau = 0.70
    pair_weight = 1.0
    annealer = ClassicalSimulatedAnnealer(n_sweeps=250, n_reads=3, seed=42)

    results = {"default": {}, "mnn_only": {}}

    for mode in ["default", "mnn_only"]:
        print(f"\n--- Candidate Filter: {mode} ---")
        matcher = QUBOMatcher({"formulation_version": "v3", "candidate_filter": mode, "num_keypoints": 50, "max_pairs": 60})

        mode_data = {}
        for cond in ALL_CONDITIONS:
            f1_unary_list, prec_unary_list, rec_unary_list = [], [], []
            f1_sa_list, prec_sa_list, rec_sa_list = [], [], []
            delta_f1_list = []

            for seed in test_seeds:
                pair = make_benchmark_pair(cond, seed=seed)
                src, ref, H_true = pair["src"], pair["ref"], pair["H_true"]
                scale = pair["scale"]
                n_possible = pair["n_possible"]
                gsd_ratio = 1.0 / scale if scale > 0 else 1.0

                kp_s, kp_r, d_s, d_r = matcher._extract_keypoints(src, ref, None, None)
                if len(kp_s) < 2 or len(kp_r) < 2:
                    f1_unary_list.append(0.0); prec_unary_list.append(0.0); rec_unary_list.append(0.0)
                    f1_sa_list.append(0.0); prec_sa_list.append(0.0); rec_sa_list.append(0.0)
                    delta_f1_list.append(0.0)
                    continue

                s_xy = np.array([k.pt for k in kp_s], dtype=np.float32)
                r_xy = np.array([k.pt for k in kp_r], dtype=np.float32)
                s_scales = np.array([k.size for k in kp_s], dtype=np.float32)
                r_scales = np.array([k.size for k in kp_r], dtype=np.float32)
                s_angles = np.array([k.angle for k in kp_s], dtype=np.float32)
                r_angles = np.array([k.angle for k in kp_r], dtype=np.float32)

                b_unary = QUBOBuilder(formulation_version="v3", tau=tau, pair_weight=0.0, candidate_filter=mode)
                b_sa = QUBOBuilder(formulation_version="v3", tau=tau, pair_weight=pair_weight, candidate_filter=mode)

                q_u = b_unary.build(s_xy, r_xy, d_s, d_r, s_scales, r_scales, s_angles, r_angles, gsd_ratio)
                q_s = b_sa.build(s_xy, r_xy, d_s, d_r, s_scales, r_scales, s_angles, r_angles, gsd_ratio)

                pairs = q_s["pairs"]
                M = q_s["n_vars"]

                def get_pts(sol):
                    sel = np.where(sol == 1)[0]
                    if len(sel) == 0:
                        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
                    p_sel = [pairs[k] for k in sel]
                    return np.array([s_xy[i] for i, j in p_sel], dtype=np.float32), np.array([r_xy[j] for i, j in p_sel], dtype=np.float32)

                sol_u = annealer.solve(q_u["Q"])["solution"]
                su_pts, ru_pts = get_pts(sol_u)
                ev_u = eval_matches_comprehensive(su_pts, ru_pts, H_true, n_possible=n_possible)
                pu, ru = ev_u["precision"], ev_u["recall"]
                f1_u = (2.0 * pu * ru / (pu + ru)) if (pu + ru) > 0 else 0.0

                sol_s = annealer.solve(q_s["Q"])["solution"]
                ss_pts, rs_pts = get_pts(sol_s)
                ev_s = eval_matches_comprehensive(ss_pts, rs_pts, H_true, n_possible=n_possible)
                ps, rs = ev_s["precision"], ev_s["recall"]
                f1_s = (2.0 * ps * rs / (ps + rs)) if (ps + rs) > 0 else 0.0

                f1_unary_list.append(f1_u)
                prec_unary_list.append(pu)
                rec_unary_list.append(ru)

                f1_sa_list.append(f1_s)
                prec_sa_list.append(ps)
                rec_sa_list.append(rs)

                delta_f1_list.append(f1_s - f1_u)

            d_arr = np.array(delta_f1_list)
            ci_low, ci_high = bootstrap_ci(d_arr)

            mode_data[cond] = {
                "unary_precision_mean": float(np.mean(prec_unary_list)),
                "unary_recall_mean": float(np.mean(rec_unary_list)),
                "unary_f1_mean": float(np.mean(f1_unary_list)),
                "sa_precision_mean": float(np.mean(prec_sa_list)),
                "sa_recall_mean": float(np.mean(rec_sa_list)),
                "sa_f1_mean": float(np.mean(f1_sa_list)),
                "delta_f1_mean": float(np.mean(d_arr)),
                "ci_low": ci_low,
                "ci_high": ci_high,
            }
            zero_str = "(CI contains 0)" if (ci_low <= 0 <= ci_high) else "*"
            print(f"  {cond:25s}: unary F1={np.mean(f1_unary_list)*100:4.1f}%, sa_v3 F1={np.mean(f1_sa_list)*100:4.1f}%, delta={np.mean(d_arr)*100:+5.2f}% [{ci_low*100:+5.2f}, {ci_high*100:+5.2f}] {zero_str}")

        results[mode] = mode_data

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Task 3: SIFT Baseline: Budget-Capped (50 kp) vs. Default (No Cap)
# ─────────────────────────────────────────────────────────────────────────────

def run_task3_sift_analysis(test_seeds: List[int] = list(range(200, 230))) -> Dict[str, Any]:
    print("\n" + "="*80)
    print("TASK 3: SIFT Keypoint Budget Analysis (50 capped vs. unlimited default)")
    print("="*80)

    target_conditions = [
        "scale_0.5",
        "scale_2.0",
        "repeated_structure",
        "combined",
        "noise_25",
        "partial_overlap",
        "rotation_45",
        "rotation_90",
    ]

    sift_results = {}
    for cond in target_conditions:
        runs_cap = []
        runs_def = []

        for seed in test_seeds:
            pair = make_benchmark_pair(cond, seed=seed)
            src, ref, H_true = pair["src"], pair["ref"], pair["H_true"]
            n_possible = pair["n_possible"]

            # Capped at 50 kp
            t0 = time.time()
            res_c = sift_ransac_baseline(src, ref, ratio_thresh=0.75, n_features=50)
            t_c = time.time() - t0
            ev_c = eval_matches_comprehensive(res_c["src_xy"], res_c["ref_xy"], H_true, n_possible=n_possible)
            p_c, r_c = ev_c["precision"], ev_c["recall"]
            ev_c["f1"] = (2.0 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
            ev_c["runtime_s"] = t_c
            runs_cap.append(ev_c)

            # Default (n_features=0, unlimited)
            t0 = time.time()
            res_d = sift_ransac_baseline(src, ref, ratio_thresh=0.75, n_features=0)
            t_d = time.time() - t0
            ev_d = eval_matches_comprehensive(res_d["src_xy"], res_d["ref_xy"], H_true, n_possible=n_possible)
            p_d, r_d = ev_d["precision"], ev_d["recall"]
            ev_d["f1"] = (2.0 * p_d * r_d / (p_d + r_d)) if (p_d + r_d) > 0 else 0.0
            ev_d["runtime_s"] = t_d
            runs_def.append(ev_d)

        def summarize(runs):
            m = [r["n_matches"] for r in runs]
            inl = [r["inliers"] for r in runs]
            prec = [r["precision"] for r in runs]
            rec = [r["recall"] for r in runs]
            f1 = [r["f1"] for r in runs]
            fails = sum(1 for r in runs if r["failed"])
            return {
                "matches_mean": float(np.mean(m)),
                "inliers_mean": float(np.mean(inl)),
                "precision_mean": float(np.mean(prec)),
                "recall_mean": float(np.mean(rec)),
                "f1_mean": float(np.mean(f1)),
                "failures": fails,
            }

        s_cap = summarize(runs_cap)
        s_def = summarize(runs_def)

        sift_results[cond] = {"capped_50": s_cap, "default_unlimited": s_def}
        print(f"  {cond:20s} | Capped(50): F1={s_cap['f1_mean']*100:4.1f}%, Inl={s_cap['inliers_mean']:4.1f}, Fails={s_cap['failures']:2d}/30 | Default(unlim): F1={s_def['f1_mean']*100:4.1f}%, Inl={s_def['inliers_mean']:5.1f}, Fails={s_def['failures']:2d}/30")

    return sift_results


# ─────────────────────────────────────────────────────────────────────────────
# Task 4: Low-Inlier Regime on 100 Fresh Seeds (300–399)
# ─────────────────────────────────────────────────────────────────────────────

def run_task4_fresh_seeds_diagnostic(fresh_seeds: List[int] = list(range(300, 400))) -> Dict[str, Any]:
    print("\n" + "="*80)
    print(f"TASK 4: Low-Inlier Regime on {len(fresh_seeds)} Fresh Seeds (300–399): sa_v3_ransac vs candidate_ransac")
    print("="*80)

    target_conditions = [
        "scale_0.5",
        "scale_2.0",
        "repeated_structure",
        "combined",
        "noise_25",
    ]
    tau = 0.70
    pair_weight = 1.0
    annealer = ClassicalSimulatedAnnealer(n_sweeps=250, n_reads=3, seed=42)
    matcher = QUBOMatcher({"formulation_version": "v3", "num_keypoints": 50, "max_pairs": 60})

    fresh_results = {}

    for cond in target_conditions:
        t_c0 = time.time()
        f1_sa_list = []
        f1_cand_list = []
        delta_list = []
        fails_sa = 0
        fails_cand = 0

        for seed in fresh_seeds:
            pair = make_benchmark_pair(cond, seed=seed)
            src, ref, H_true = pair["src"], pair["ref"], pair["H_true"]
            scale = pair["scale"]
            n_possible = pair["n_possible"]
            gsd_ratio = 1.0 / scale if scale > 0 else 1.0

            kp_s, kp_r, d_s, d_r = matcher._extract_keypoints(src, ref, None, None)
            if len(kp_s) < 2 or len(kp_r) < 2:
                f1_sa_list.append(0.0)
                f1_cand_list.append(0.0)
                delta_list.append(0.0)
                fails_sa += 1
                fails_cand += 1
                continue

            s_xy = np.array([k.pt for k in kp_s], dtype=np.float32)
            r_xy = np.array([k.pt for k in kp_r], dtype=np.float32)
            s_scales = np.array([k.size for k in kp_s], dtype=np.float32)
            r_scales = np.array([k.size for k in kp_r], dtype=np.float32)
            s_angles = np.array([k.angle for k in kp_s], dtype=np.float32)
            r_angles = np.array([k.angle for k in kp_r], dtype=np.float32)

            builder = QUBOBuilder(
                formulation_version="v3", tau=tau, pair_weight=pair_weight,
                scale_normalization=True, candidate_filter="default"
            )
            qd = builder.build(s_xy, r_xy, d_s, d_r, s_scales, r_scales, s_angles, r_angles, gsd_ratio)
            Q = qd["Q"]
            pairs = qd["pairs"]
            M = qd["n_vars"]

            # 1. candidate_ransac
            cand_s = np.array([s_xy[i] for i, j in pairs], dtype=np.float32) if len(pairs) > 0 else np.empty((0, 2), dtype=np.float32)
            cand_r = np.array([r_xy[j] for i, j in pairs], dtype=np.float32) if len(pairs) > 0 else np.empty((0, 2), dtype=np.float32)
            if len(cand_s) >= 4:
                H_c, m_c = cv2.findHomography(cand_s, cand_r, cv2.RANSAC, 3.0)
                if m_c is not None:
                    in_c = m_c.ravel() == 1
                    cand_s, cand_r = cand_s[in_c], cand_r[in_c]
            ev_cand = eval_matches_comprehensive(cand_s, cand_r, H_true, n_possible=n_possible)
            p_c, r_c = ev_cand["precision"], ev_cand["recall"]
            f1_c = (2.0 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
            if ev_cand["failed"]:
                fails_cand += 1

            # 2. sa_v3_ransac
            sol_sa = annealer.solve(Q)["solution"]
            sel = np.where(sol_sa == 1)[0]
            if len(sel) > 0:
                p_sel = [pairs[k] for k in sel]
                sa_s = np.array([s_xy[i] for i, j in p_sel], dtype=np.float32)
                sa_r = np.array([r_xy[j] for i, j in p_sel], dtype=np.float32)
            else:
                sa_s = np.empty((0, 2), dtype=np.float32)
                sa_r = np.empty((0, 2), dtype=np.float32)

            if len(sa_s) >= 4:
                H_sar, m_sar = cv2.findHomography(sa_s, sa_r, cv2.RANSAC, 3.0)
                if m_sar is not None:
                    in_sar = m_sar.ravel() == 1
                    sa_s, sa_r = sa_s[in_sar], sa_r[in_sar]
            ev_sa = eval_matches_comprehensive(sa_s, sa_r, H_true, n_possible=n_possible)
            p_s, r_s = ev_sa["precision"], ev_sa["recall"]
            f1_s = (2.0 * p_s * r_s / (p_s + r_s)) if (p_s + r_s) > 0 else 0.0
            if ev_sa["failed"]:
                fails_sa += 1

            f1_sa_list.append(f1_s)
            f1_cand_list.append(f1_c)
            delta_list.append(f1_s - f1_c)

        d_arr = np.array(delta_list)
        ci_low, ci_high = bootstrap_ci(d_arr)

        fresh_results[cond] = {
            "sa_v3_ransac_f1": float(np.mean(f1_sa_list)),
            "candidate_ransac_f1": float(np.mean(f1_cand_list)),
            "delta_f1_mean": float(np.mean(d_arr)),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "fails_sa_v3_ransac": fails_sa,
            "fails_candidate_ransac": fails_cand,
            "n_seeds": len(fresh_seeds),
        }
        zero_str = "(CI contains 0)" if (ci_low <= 0 <= ci_high) else "*"
        print(f"  {cond:20s} | sa_v3_ransac F1={np.mean(f1_sa_list)*100:4.1f}% (fails: {fails_sa:2d}/100) | candidate_ransac F1={np.mean(f1_cand_list)*100:4.1f}% (fails: {fails_cand:2d}/100) | delta={np.mean(d_arr)*100:+5.2f}% [{ci_low*100:+5.2f}, {ci_high*100:+5.2f}] {zero_str} ({time.time()-t_c0:.1f}s)")

    return fresh_results


def main():
    t0 = time.time()
    t1_res = run_task1_maxweight_diagnostic()
    t2_res = run_task2_unary_vs_sav3()
    t3_res = run_task3_sift_analysis()
    t4_res = run_task4_fresh_seeds_diagnostic()

    all_round6 = {
        "task1_maxweight_diagnostic": t1_res,
        "task2_unary_vs_sav3": t2_res,
        "task3_sift_budget_analysis": t3_res,
        "task4_fresh_seeds_100": t4_res,
    }

    out_file = RESULTS_DIR / "round6_diagnostics.json"
    with open(out_file, "w") as f:
        json.dump(all_round6, f, indent=2)

    print(f"\nAll Round 6 diagnostics completed in {time.time()-t0:.1f}s. Saved to {out_file}")


if __name__ == "__main__":
    main()
