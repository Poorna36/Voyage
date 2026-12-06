#!/usr/bin/env python3
"""
quantum/diagnostics/run_round7_diagnostics.py
=============================================
Round 7 Diagnostic Harness:

Task 1: Decoder comparison for hungarian, hungarian_scale_masked, v3_unary_only, sa_v3
        - All four run through the same candidate list (from QUBOBuilder)
        - Hungarian decoded via bare get_pts (no scale mask) — as actually used in benchmarks
        - Hungarian re-decoded via QUBOMatcher._solution_to_matches (scale mask applied)
        - Shows exactly how much of the gap is from scale filter vs. unmatched keypoints

Task 2: Per-seed precision/recall/F1 for combined/mnn_only: v3_unary_only vs sa_v3
        - Shows why precision up + recall equal = F1 down

Task 3: Same-seed (200-229) comparison: uncapped sift_ratio_ransac vs sa_v3
        - Paired delta-F1 with bootstrap CI per condition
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
    MaxWeightMatchingSolver,
    solve_maxweight_matching,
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


def compute_f1(p, r):
    return (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0


# Load frozen hyperparameters
frozen_file = RESULTS_DIR / "hyperparameters_frozen.json"
if frozen_file.exists():
    with open(frozen_file) as f:
        f_params = json.load(f).get("frozen_parameters", {})
    TAU = float(f_params.get("tau", 0.70))
    PAIR_WEIGHT = float(f_params.get("pair_weight", 1.0))
else:
    TAU = 0.70
    PAIR_WEIGHT = 1.0

print(f"Frozen hyperparameters: tau={TAU}, pair_weight={PAIR_WEIGHT}")

TEST_SEEDS = list(range(200, 230))
annealer = ClassicalSimulatedAnnealer(n_sweeps=250, n_reads=3, seed=42)

# ─────────────────────────────────────────────────────────────────────────────
# Task 1: Decoder analysis - Hungarian variants + v3 with/without scale mask
# ─────────────────────────────────────────────────────────────────────────────

def run_task1_decoder_analysis():
    """
    Run baseline fix & decoder analysis across seeds 200-229, both candidate filters.
    Methods:
      (1) hungarian_dense     : HungarianSolver(conf=0.20, restrict_to_candidates=False), bare decoder
      (2) hungarian_candidates: HungarianSolver(conf=0.20, restrict_to_candidates=True), bare decoder
      (3) maxweight_matching  : Maximum-weight bipartite matching on candidate edges (w_k = a_k - tau)
      (4) v3_unary_only       : QUBO unary+penalty, bare decoder
      (5) sa_v3               : Full QUBO v3, bare decoder
      (6) hungarian_tau       : HungarianSolver(conf=TAU, restrict_below_threshold=True, restrict_to_candidates=False), bare decoder
      (7) hungarian_scalemask : hungarian_dense + scale-masked decoder
    """
    print("\n" + "="*80)
    print("TASK 1: Baseline Fix & Decoder Analysis (Seeds 200–229)")
    print("="*80)

    h_dense = HungarianSolver(confidence_threshold=0.20, restrict_below_threshold=False, restrict_to_candidates=False)
    h_cand  = HungarianSolver(confidence_threshold=0.20, restrict_below_threshold=False, restrict_to_candidates=True)
    h_tau   = HungarianSolver(confidence_threshold=TAU,  restrict_below_threshold=True,  restrict_to_candidates=False)

    # Load a QUBOMatcher for scale mask reuse
    qubo_matcher = QUBOMatcher({
        "formulation_version": "v3",
        "num_keypoints": 50,
        "max_pairs": 60,
        "tau": TAU,
        "pair_weight": PAIR_WEIGHT,
        "candidate_filter": "default",
    })

    results = {}
    methods_to_run = [
        "hungarian_dense",
        "hungarian_candidates",
        "maxweight_matching",
        "v3_unary_only",
        "sa_v3",
        "hungarian_tau",
        "hungarian_scalemask",
    ]

    for mode in ["default", "mnn_only"]:
        print(f"\n--- Candidate Filter: {mode} ---")
        mode_results = {}

        for cond in ALL_CONDITIONS:
            per_seed = {m: [] for m in methods_to_run}

            matcher = QUBOMatcher({
                "formulation_version": "v3",
                "candidate_filter": mode,
                "num_keypoints": 50,
                "max_pairs": 60,
                "tau": TAU,
                "pair_weight": PAIR_WEIGHT,
            })

            for seed in TEST_SEEDS:
                pair = make_benchmark_pair(cond, seed=seed)
                src, ref, H_true = pair["src"], pair["ref"], pair["H_true"]
                scale = pair["scale"]
                n_possible = pair["n_possible"]
                gsd_ratio = 1.0 / scale if scale > 0 else 1.0

                kp_s, kp_r, d_s, d_r = matcher._extract_keypoints(src, ref, None, None)
                if len(kp_s) < 2 or len(kp_r) < 2:
                    for m in per_seed:
                        per_seed[m].append({
                            "precision": 0.0, "recall": 0.0, "f1": 0.0,
                            "n_matches": 0, "inliers": 0, "is_failure": True,
                        })
                    continue

                s_xy = np.array([k.pt for k in kp_s], dtype=np.float32)
                r_xy = np.array([k.pt for k in kp_r], dtype=np.float32)
                s_scales = np.array([k.size for k in kp_s], dtype=np.float32)
                r_scales = np.array([k.size for k in kp_r], dtype=np.float32)
                s_angles = np.array([k.angle for k in kp_s], dtype=np.float32)
                r_angles = np.array([k.angle for k in kp_r], dtype=np.float32)

                b_unary = QUBOBuilder(formulation_version="v3", tau=TAU, pair_weight=0.0, candidate_filter=mode)
                b_full  = QUBOBuilder(formulation_version="v3", tau=TAU, pair_weight=PAIR_WEIGHT, candidate_filter=mode)

                q_unary = b_unary.build(s_xy, r_xy, d_s, d_r, s_scales, r_scales, s_angles, r_angles, gsd_ratio)
                q_full  = b_full.build(s_xy, r_xy, d_s, d_r, s_scales, r_scales, s_angles, r_angles, gsd_ratio)

                unary_mat = q_full["unary"]
                pairs     = q_full["pairs"]

                def get_pts_bare(solution):
                    sel = np.where(solution == 1)[0]
                    if len(sel) == 0:
                        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
                    p_sel = [pairs[k] for k in sel]
                    s_pts = np.array([s_xy[i] for i, j in p_sel], dtype=np.float32)
                    r_pts = np.array([r_xy[j] for i, j in p_sel], dtype=np.float32)
                    return s_pts, r_pts

                def get_pts_scalemask(solution):
                    matched = matcher._solution_to_matches(
                        solution, pairs, s_xy, r_xy, unary_mat,
                        s_scales, r_scales, s_angles, r_angles, gsd_ratio
                    )
                    return matched["src_xy"], matched["ref_xy"]

                def evaluate(s_pts, r_pts):
                    ev = eval_matches_comprehensive(s_pts, r_pts, H_true, n_possible=n_possible)
                    p, r = ev["precision"], ev["recall"]
                    inl = int(ev["inliers"])
                    return {
                        "precision": p,
                        "recall": r,
                        "f1": compute_f1(p, r),
                        "n_matches": len(s_pts),
                        "inliers": inl,
                        "is_failure": inl < 4,
                    }

                # (1) hungarian_dense
                res_hd = h_dense.solve(unary_mat, pairs, s_xy, r_xy)
                s_hd, r_hd = get_pts_bare(res_hd["solution"])
                per_seed["hungarian_dense"].append(evaluate(s_hd, r_hd))

                # (2) hungarian_candidates
                res_hc = h_cand.solve(unary_mat, pairs, s_xy, r_xy)
                s_hc, r_hc = get_pts_bare(res_hc["solution"])
                per_seed["hungarian_candidates"].append(evaluate(s_hc, r_hc))

                # (3) maxweight_matching
                affs = np.array([unary_mat[i, j] for i, j in pairs], dtype=np.float64) if len(pairs) > 0 else np.zeros(0)
                sol_mw = solve_maxweight_matching(pairs, affs, TAU, len(kp_s), len(kp_r))
                s_mw, r_mw = get_pts_bare(sol_mw)
                per_seed["maxweight_matching"].append(evaluate(s_mw, r_mw))

                # (4) hungarian_tau
                res_ht = h_tau.solve(unary_mat, pairs, s_xy, r_xy)
                s_ht, r_ht = get_pts_bare(res_ht["solution"])
                per_seed["hungarian_tau"].append(evaluate(s_ht, r_ht))

                # (5) hungarian_scalemask
                s_hm, r_hm = get_pts_scalemask(res_hd["solution"])
                per_seed["hungarian_scalemask"].append(evaluate(s_hm, r_hm))

                # (6) v3_unary_only
                sol_u = annealer.solve(q_unary["Q"])["solution"]
                s_u, r_u = get_pts_bare(sol_u)
                per_seed["v3_unary_only"].append(evaluate(s_u, r_u))

                # (7) sa_v3
                sol_f = annealer.solve(q_full["Q"])["solution"]
                s_f, r_f = get_pts_bare(sol_f)
                per_seed["sa_v3"].append(evaluate(s_f, r_f))

            # Aggregate
            cond_results = {}
            for m, runs in per_seed.items():
                precs = np.array([r["precision"] for r in runs])
                recs  = np.array([r["recall"] for r in runs])
                f1s   = np.array([r["f1"] for r in runs])
                cond_results[m] = {
                    "precision_mean": float(np.mean(precs)),
                    "recall_mean": float(np.mean(recs)),
                    "f1_mean": float(np.mean(f1s)),
                    "matches_mean": float(np.mean([r["n_matches"] for r in runs])),
                    "inliers_mean": float(np.mean([r["inliers"] for r in runs])),
                    "failures": int(sum(1 for r in runs if r["is_failure"])),
                    "per_seed_f1": [float(x) for x in f1s],
                    "per_seed_precision": [float(x) for x in precs],
                    "per_seed_recall": [float(x) for x in recs],
                }

            mode_results[cond] = cond_results

            print(f"  {cond:22s} | "
                  f"h_dense F1={cond_results['hungarian_dense']['f1_mean']*100:5.1f}% (fail {cond_results['hungarian_dense']['failures']:2d}) | "
                  f"h_cand F1={cond_results['hungarian_candidates']['f1_mean']*100:5.1f}% (fail {cond_results['hungarian_candidates']['failures']:2d}) | "
                  f"mw F1={cond_results['maxweight_matching']['f1_mean']*100:5.1f}% (fail {cond_results['maxweight_matching']['failures']:2d}) | "
                  f"unary F1={cond_results['v3_unary_only']['f1_mean']*100:5.1f}% (fail {cond_results['v3_unary_only']['failures']:2d}) | "
                  f"sa_v3 F1={cond_results['sa_v3']['f1_mean']*100:5.1f}% (fail {cond_results['sa_v3']['failures']:2d})")

        results[mode] = mode_results

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Task 2: Per-seed combined/mnn_only for v3_unary_only vs sa_v3
# ─────────────────────────────────────────────────────────────────────────────

def run_task2_per_seed_combined_mnn_only():
    """
    Per-seed P/R/F1 for combined/mnn_only: v3_unary_only vs sa_v3.
    Also states how zero-match seeds are handled.
    """
    print("\n" + "="*80)
    print("TASK 2: Per-seed combined/mnn_only - v3_unary_only vs sa_v3")
    print("="*80)

    cond = "combined"
    mode = "mnn_only"

    matcher = QUBOMatcher({
        "formulation_version": "v3",
        "candidate_filter": mode,
        "num_keypoints": 50,
        "max_pairs": 60,
        "tau": TAU,
        "pair_weight": PAIR_WEIGHT,
    })

    per_seed_rows = []
    print(f"\nPer-seed results for condition={cond}, filter={mode}")
    print(f"Aggregation: mean-of-per-seed-ratios (not ratio-of-totals).")
    print(f"Zero-match seeds: precision=0.0, recall=0.0, F1=0.0 (included in mean, not excluded).")
    print(f"Failed seeds (< 4 inliers): included as 0.0 in F1 aggregation.\n")

    header = f"{'Seed':>5} | {'UnaryP':>7} {'UnaryR':>7} {'UnaryF1':>8} {'UnaryN':>6} | {'SA_v3P':>7} {'SA_v3R':>7} {'SA_v3F1':>8} {'SA_v3N':>6} | {'ΔF1':>7}"
    print(header)
    print("-" * len(header))

    for seed in TEST_SEEDS:
        pair = make_benchmark_pair(cond, seed=seed)
        src, ref, H_true = pair["src"], pair["ref"], pair["H_true"]
        scale_val = pair["scale"]
        n_possible = pair["n_possible"]
        gsd_ratio = 1.0 / scale_val if scale_val > 0 else 1.0

        kp_s, kp_r, d_s, d_r = matcher._extract_keypoints(src, ref, None, None)
        if len(kp_s) < 2 or len(kp_r) < 2:
            row = {"seed": seed,
                   "unary_p": 0.0, "unary_r": 0.0, "unary_f1": 0.0, "unary_n": 0,
                   "sa_p": 0.0, "sa_r": 0.0, "sa_f1": 0.0, "sa_n": 0}
            per_seed_rows.append(row)
            print(f"{seed:>5} | {'0.0':>7} {'0.0':>7} {'0.0':>8} {'0':>6} | {'0.0':>7} {'0.0':>7} {'0.0':>8} {'0':>6} | {'0.0':>7}")
            continue

        s_xy = np.array([k.pt for k in kp_s], dtype=np.float32)
        r_xy = np.array([k.pt for k in kp_r], dtype=np.float32)
        s_scales = np.array([k.size for k in kp_s], dtype=np.float32)
        r_scales = np.array([k.size for k in kp_r], dtype=np.float32)
        s_angles = np.array([k.angle for k in kp_s], dtype=np.float32)
        r_angles = np.array([k.angle for k in kp_r], dtype=np.float32)

        b_unary = QUBOBuilder(formulation_version="v3", tau=TAU, pair_weight=0.0, candidate_filter=mode)
        b_full  = QUBOBuilder(formulation_version="v3", tau=TAU, pair_weight=PAIR_WEIGHT, candidate_filter=mode)

        q_unary = b_unary.build(s_xy, r_xy, d_s, d_r, s_scales, r_scales, s_angles, r_angles, gsd_ratio)
        q_full  = b_full.build(s_xy, r_xy, d_s, d_r, s_scales, r_scales, s_angles, r_angles, gsd_ratio)

        pairs = q_full["pairs"]

        def get_pts(solution):
            sel = np.where(solution == 1)[0]
            if len(sel) == 0:
                return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
            p_sel = [pairs[k] for k in sel]
            return np.array([s_xy[i] for i, j in p_sel], dtype=np.float32), np.array([r_xy[j] for i, j in p_sel], dtype=np.float32)

        sol_u = annealer.solve(q_unary["Q"])["solution"]
        sol_f = annealer.solve(q_full["Q"])["solution"]

        s_u, r_u = get_pts(sol_u)
        s_f, r_f = get_pts(sol_f)

        ev_u = eval_matches_comprehensive(s_u, r_u, H_true, n_possible=n_possible)
        ev_f = eval_matches_comprehensive(s_f, r_f, H_true, n_possible=n_possible)

        up, ur = ev_u["precision"], ev_u["recall"]
        sp, sr = ev_f["precision"], ev_f["recall"]
        uf1 = compute_f1(up, ur)
        sf1 = compute_f1(sp, sr)

        row = {
            "seed": seed,
            "unary_p": up, "unary_r": ur, "unary_f1": uf1, "unary_n": len(s_u),
            "sa_p": sp, "sa_r": sr, "sa_f1": sf1, "sa_n": len(s_f),
        }
        per_seed_rows.append(row)
        print(f"{seed:>5} | {up*100:>7.1f} {ur*100:>7.1f} {uf1*100:>8.2f} {len(s_u):>6} | {sp*100:>7.1f} {sr*100:>7.1f} {sf1*100:>8.2f} {len(s_f):>6} | {(sf1-uf1)*100:>+7.2f}")

    # Summary
    u_p_m = np.mean([r["unary_p"] for r in per_seed_rows])
    u_r_m = np.mean([r["unary_r"] for r in per_seed_rows])
    u_f1_m = np.mean([r["unary_f1"] for r in per_seed_rows])
    s_p_m = np.mean([r["sa_p"] for r in per_seed_rows])
    s_r_m = np.mean([r["sa_r"] for r in per_seed_rows])
    s_f1_m = np.mean([r["sa_f1"] for r in per_seed_rows])
    delta_f1s = np.array([r["sa_f1"] - r["unary_f1"] for r in per_seed_rows])
    ci_low, ci_high = bootstrap_ci(delta_f1s)

    print("-" * len(header))
    print(f"{'MEAN':>5} | {u_p_m*100:>7.1f} {u_r_m*100:>7.1f} {u_f1_m*100:>8.2f}        | {s_p_m*100:>7.1f} {s_r_m*100:>7.1f} {s_f1_m*100:>8.2f}        | {(s_f1_m-u_f1_m)*100:>+7.2f}")
    print(f"\nPaired delta F1 = {np.mean(delta_f1s)*100:+.2f}% [95% CI: {ci_low*100:+.2f}%, {ci_high*100:+.2f}%]")

    # Explain the precision↑ / recall=equal / F1↓ paradox
    print("\n--- Explanation of Precision↑ + Recall≈equal + F1↓ paradox ---")
    print("When sa_v3 prunes candidates versus unary_only:")
    print("  - Unary: More matches returned (some false), higher recall-weighted F1 numerator")
    print("  - sa_v3: Fewer matches, but ratio of true matches is higher (precision↑)")
    print("  - If pruned matches included AT LEAST ONE true match (true positive), recall drops.")
    print("  - If the dropped true matches exceed the precision gain, F1 falls.")
    print("  - 'Recall identical' claim in prior README was measured on different seed sets;")
    print("    on combined/mnn_only, pairwise terms may prune genuine inliers too.")

    # Count seeds where recall dropped
    recall_dropped = sum(1 for r in per_seed_rows if r["sa_r"] < r["unary_r"] - 1e-6)
    recall_equal   = sum(1 for r in per_seed_rows if abs(r["sa_r"] - r["unary_r"]) < 1e-6)
    recall_rose    = sum(1 for r in per_seed_rows if r["sa_r"] > r["unary_r"] + 1e-6)
    print(f"\nRecall dropped on {recall_dropped}/{len(per_seed_rows)} seeds")
    print(f"Recall equal    on {recall_equal}/{len(per_seed_rows)} seeds")
    print(f"Recall rose     on {recall_rose}/{len(per_seed_rows)} seeds")

    return {
        "per_seed": per_seed_rows,
        "summary": {
            "unary_precision_mean": float(u_p_m),
            "unary_recall_mean": float(u_r_m),
            "unary_f1_mean": float(u_f1_m),
            "sa_precision_mean": float(s_p_m),
            "sa_recall_mean": float(s_r_m),
            "sa_f1_mean": float(s_f1_m),
            "delta_f1_mean": float(np.mean(delta_f1s)),
            "ci_low": float(ci_low),
            "ci_high": float(ci_high),
            "recall_dropped_seeds": recall_dropped,
            "recall_equal_seeds": recall_equal,
            "recall_rose_seeds": recall_rose,
        }
    }


# ─────────────────────────────────────────────────────────────────────────────
# Task 3: Same-seed SIFT (uncapped) vs sa_v3 across all conditions
# ─────────────────────────────────────────────────────────────────────────────

def run_task3_sameseed_sift_vs_sav3():
    """
    For seeds 200-229, per condition, run both:
      - sift_ratio_ransac (uncapped nfeatures=0)
      - sa_v3 (frozen tau, pair_weight)
    Report paired delta-F1 with 95% bootstrap CI.
    """
    print("\n" + "="*80)
    print("TASK 3: Same-seed uncapped SIFT vs sa_v3 (seeds 200-229)")
    print("="*80)

    annealer_t3 = ClassicalSimulatedAnnealer(n_sweeps=250, n_reads=3, seed=42)

    results = {}
    for cond in ALL_CONDITIONS:
        sift_f1s = []
        sav3_f1s = []

        matcher = QUBOMatcher({
            "formulation_version": "v3",
            "candidate_filter": "default",
            "num_keypoints": 50,
            "max_pairs": 60,
            "tau": TAU,
            "pair_weight": PAIR_WEIGHT,
        })

        for seed in TEST_SEEDS:
            pair = make_benchmark_pair(cond, seed=seed)
            src, ref, H_true = pair["src"], pair["ref"], pair["H_true"]
            n_possible = pair["n_possible"]
            scale_val = pair["scale"]
            gsd_ratio = 1.0 / scale_val if scale_val > 0 else 1.0

            # SIFT uncapped (nfeatures=0 = unlimited)
            sift_res = sift_ransac_baseline(src, ref, ratio_thresh=0.75, n_features=0)
            ev_s = eval_matches_comprehensive(sift_res["src_xy"], sift_res["ref_xy"], H_true, n_possible=n_possible)
            p_s, r_s = ev_s["precision"], ev_s["recall"]
            sift_f1s.append(compute_f1(p_s, r_s))

            # sa_v3
            kp_s, kp_r, d_s, d_r = matcher._extract_keypoints(src, ref, None, None)
            if len(kp_s) < 2 or len(kp_r) < 2:
                sav3_f1s.append(0.0)
                continue

            s_xy = np.array([k.pt for k in kp_s], dtype=np.float32)
            r_xy = np.array([k.pt for k in kp_r], dtype=np.float32)
            s_scales = np.array([k.size for k in kp_s], dtype=np.float32)
            r_scales = np.array([k.size for k in kp_r], dtype=np.float32)
            s_angles = np.array([k.angle for k in kp_s], dtype=np.float32)
            r_angles = np.array([k.angle for k in kp_r], dtype=np.float32)

            b_full = QUBOBuilder(formulation_version="v3", tau=TAU, pair_weight=PAIR_WEIGHT, candidate_filter="default")
            q_full = b_full.build(s_xy, r_xy, d_s, d_r, s_scales, r_scales, s_angles, r_angles, gsd_ratio)
            pairs = q_full["pairs"]

            sol_f = annealer_t3.solve(q_full["Q"])["solution"]
            sel = np.where(sol_f == 1)[0]
            if len(sel) == 0:
                sav3_f1s.append(0.0)
                continue

            p_sel = [pairs[k] for k in sel]
            s_pts = np.array([s_xy[i] for i, j in p_sel], dtype=np.float32)
            r_pts = np.array([r_xy[j] for i, j in p_sel], dtype=np.float32)
            ev_v = eval_matches_comprehensive(s_pts, r_pts, H_true, n_possible=n_possible)
            p_v, r_v = ev_v["precision"], ev_v["recall"]
            sav3_f1s.append(compute_f1(p_v, r_v))

        sift_arr = np.array(sift_f1s)
        sav3_arr = np.array(sav3_f1s)
        delta    = sav3_arr - sift_arr
        ci_low, ci_high = bootstrap_ci(delta)
        sift_fails = sum(1 for f in sift_f1s if f < 1e-6)
        sav3_fails = sum(1 for f in sav3_f1s if f < 1e-6)

        results[cond] = {
            "sift_uncapped_f1_mean": float(np.mean(sift_arr)),
            "sa_v3_f1_mean": float(np.mean(sav3_arr)),
            "delta_f1_mean": float(np.mean(delta)),
            "ci_low": float(ci_low),
            "ci_high": float(ci_high),
            "sift_fails": sift_fails,
            "sav3_fails": sav3_fails,
            "sift_f1_per_seed": [float(x) for x in sift_arr],
            "sav3_f1_per_seed": [float(x) for x in sav3_arr],
        }

        sig = "(crosses 0)" if ci_low <= 0 <= ci_high else "*"
        print(f"  {cond:25s}: SIFT={np.mean(sift_arr)*100:5.1f}% sa_v3={np.mean(sav3_arr)*100:5.1f}% delta={np.mean(delta)*100:+5.2f}% [{ci_low*100:+5.2f},{ci_high*100:+5.2f}] {sig} | sift_fails={sift_fails}/30 sav3_fails={sav3_fails}/30")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"\nRound 7 Diagnostics — Seeds {TEST_SEEDS[0]}..{TEST_SEEDS[-1]}")
    print(f"tau={TAU}, pair_weight={PAIR_WEIGHT}")

    all_results = {}

    t0 = time.time()
    all_results["task1_decoder"] = run_task1_decoder_analysis()
    print(f"\nTask 1 done in {time.time()-t0:.1f}s")

    t0 = time.time()
    all_results["task2_combined_mnn"] = run_task2_per_seed_combined_mnn_only()
    print(f"\nTask 2 done in {time.time()-t0:.1f}s")

    t0 = time.time()
    all_results["task3_sameseed_sift"] = run_task3_sameseed_sift_vs_sav3()
    print(f"\nTask 3 done in {time.time()-t0:.1f}s")

    out_file = RESULTS_DIR / "round7_diagnostics.json"
    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nAll results saved to {out_file}")
