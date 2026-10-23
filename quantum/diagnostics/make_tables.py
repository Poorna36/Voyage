#!/usr/bin/env python3
"""
quantum/diagnostics/make_tables.py
==================================
Builds formatted Markdown tables for the Round 5 Quantum Matching Report
from committed JSON files in quantum/results/*.json.

Usage:
    python3 quantum/diagnostics/make_tables.py [--table TABLE_NAME] [--all]
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = REPO_ROOT / "quantum" / "results"


def get_commit_hash() -> str:
    """Return the current HEAD commit hash."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "UNKNOWN_COMMIT"


def format_header(title: str, command: str, commit_hash: str) -> str:
    """Standard header for all generated tables."""
    return (
        f"### {title}\n\n"
        f"**Command:** `{command}`  \n"
        f"**Commit Hash:** `{commit_hash}`\n\n"
    )


def make_hyperparameter_table(json_path: Optional[Path] = None) -> str:
    """Table 1: Hyperparameter sweep and frozen parameters."""
    if json_path is None:
        json_path = RESULTS_DIR / "hyperparameters_frozen.json"
    if not json_path.exists():
        return f"> [!WARNING]\n> File `{json_path}` does not exist yet. Run tuning sweep first."

    with open(json_path) as f:
        data = json.load(f)

    commit = get_commit_hash()
    cmd = f"python3 quantum/diagnostics/make_tables.py --table hyperparameters"
    lines = [format_header("Table 1: Hyperparameter Tuning (Seeds 100–109) & Frozen Values", cmd, commit)]

    frozen = data.get("frozen_parameters", {})
    lines.append("#### Frozen Hyperparameter Configuration (Tuning Seeds 100–109)")
    lines.append("| Hyperparameter | Frozen Value | Selection Rationale / Tuning Grid |")
    lines.append("|---|---|---|")
    lines.append(f"| `tau` (affinity shift) | `{frozen.get('tau', 0.50)}` | Grid sweep over [0.3, 0.4, 0.5, 0.6, 0.7] & percentiles [50th, 60th, 70th] |")
    lines.append(f"| `pair_weight` ($w_{{pair}}$) | `{frozen.get('pair_weight', 1.0)}` | Multipliers [0.5, 1.0, 2.0] x base weight |")
    lines.append(f"| `scale_normalization` | `{frozen.get('scale_normalization', True)}` | Degree scaling $w_{{eff}} = w_{{pair}} / \\max(1, \\sqrt{{M}})$ |")
    lines.append(f"| `lambda_penalty` (dynamic) | `dynamic` (margin `{frozen.get('lambda_margin', 1.25)}`) | $\\lambda = \\max(5.0, 1.25 \\times 0.5 \\times \\max_k \\text{{gain}}_k)$ guarantees feasibility |")
    lines.append(f"| `candidate_filter` | `{frozen.get('candidate_filter', 'default')}` | MNN + Lowe ratio test ($d_1/d_2 < 0.80$) |")
    lines.append("")

    sweep_results = data.get("sweep_summary", [])
    if sweep_results:
        lines.append("#### Tuning Grid Search Results on Seeds 100–109")
        lines.append("| Config / Grid Point | Mean F1 (%) | Mean Inliers | Mean Precision (%) | Mean Recall (%) | Total Failures (out of 120 runs) |")
        lines.append("|---|---|---|---|---|---|")
        for row in sweep_results:
            name = row.get("name", "config")
            f1 = row.get("mean_f1", 0.0) * 100.0
            inl = row.get("mean_inliers", 0.0)
            prec = row.get("mean_precision", 0.0) * 100.0
            rec = row.get("mean_recall", 0.0) * 100.0
            fails = row.get("total_failures", 0)
            lines.append(f"| `{name}` | {f1:.1f}% | {inl:.2f} | {prec:.1f}% | {rec:.1f}% | {fails}/120 |")
        lines.append("")

    return "\n".join(lines)


def make_attribution_table(json_path: Optional[Path] = None) -> str:
    """Table 2: Attribution controls on held-out test seeds (200-229)."""
    if json_path is None:
        json_path = RESULTS_DIR / "attribution_test_seeds.json"
    if not json_path.exists():
        return f"> [!WARNING]\n> File `{json_path}` does not exist yet. Run attribution diagnostic first."

    with open(json_path) as f:
        data = json.load(f)

    commit = get_commit_hash()
    cmd = f"python3 quantum/diagnostics/make_tables.py --table attribution"
    lines = [format_header("Table 2: Attribution Controls on Held-Out Test Seeds (Seeds 200–229, 30 seeds)", cmd, commit)]

    for mode in ["default", "mnn_only"]:
        mode_data = data.get(mode, {})
        if not mode_data:
            continue
        mode_title = "Default Filter (MNN + Ratio Test 0.80)" if mode == "default" else "MNN-Only Filter (No Ratio Test, High Ambiguity)"
        lines.append(f"#### Candidate Filter: {mode_title}\n")
        lines.append("| Condition | Plain Hungarian F1 (%) | Hungarian Thr ($\\ge \\tau$) F1 (%) | v3 Unary-Only F1 (%) | v3 + Dist Ratio F1 (%) | v3 + Rel Angle F1 (%) | Full sa_v3 F1 (%) | Hungarian Thr + RANSAC F1 (%) | sa_v3 + RANSAC F1 (%) |")
        lines.append("|---|---|---|---|---|---|---|---|---|")

        for cond, methods in mode_data.items():
            h_p = (methods.get("hungarian_dense") or methods.get("hungarian", {})).get("mean_f1", 0.0) * 100.0
            h_t = methods.get("hungarian_thresholded", {}).get("mean_f1", 0.0) * 100.0
            u_o = methods.get("v3_unary_only", {}).get("mean_f1", 0.0) * 100.0
            d_r = methods.get("v3_dist_only", {}).get("mean_f1", 0.0) * 100.0
            r_a = methods.get("v3_angle_only", {}).get("mean_f1", 0.0) * 100.0
            f_v = methods.get("sa_v3", {}).get("mean_f1", 0.0) * 100.0
            h_r = methods.get("hungarian_thresholded_ransac", {}).get("mean_f1", 0.0) * 100.0
            s_r = methods.get("sa_v3_ransac", {}).get("mean_f1", 0.0) * 100.0

            lines.append(
                f"| `{cond}` | {h_p:.1f}% | {h_t:.1f}% | {u_o:.1f}% | {d_r:.1f}% | {r_a:.1f}% | {f_v:.1f}% | {h_r:.1f}% | {s_r:.1f}% |"
            )
        lines.append("")

    return "\n".join(lines)


def make_benchmark_table(json_path: Optional[Path] = None) -> str:
    """Table 3: Comprehensive benchmark metrics and paired F1 differences on test seeds."""
    if json_path is None:
        json_path = RESULTS_DIR / "benchmark_test_seeds.json"
    if not json_path.exists():
        return f"> [!WARNING]\n> File `{json_path}` does not exist yet. Run test-seed benchmark first."

    with open(json_path) as f:
        data = json.load(f)

    commit = get_commit_hash()
    cmd = f"python3 quantum/diagnostics/make_tables.py --table benchmark"
    lines = [format_header("Table 3: Held-Out Benchmark Results (Seeds 200–229, 30 seeds per condition)", cmd, commit)]

    summary = data.get("summary", {})
    conditions = list(summary.keys())

    # 1. Main metrics table for primary methods
    primary_methods = [
        "sift_ratio_ransac",
        "sift_noratio_ransac",
        "candidate_ransac",
        "hungarian_dense",
        "hungarian_thresholded",
        "spectral_matching",
        "sa_v3",
        "sa_v3_ransac",
    ]

    for cond in conditions:
        lines.append(f"#### Condition: `{cond}`\n")
        lines.append("| Method | Matches | Inliers | Precision (%) [95% CI] | Recall (%) [95% CI] | F1 (%) [95% CI] | Med Err (px) | Failures (<4 inl) | Runtime (s) |")
        lines.append("|---|---|---|---|---|---|---|---|---|")

        cond_res = summary[cond]
        for m in primary_methods:
            if m not in cond_res:
                continue
            r = cond_res[m]
            n_m = f"{r['matches_mean']:.1f} ± {r['matches_std']:.1f}"
            inl = f"{r['inliers_mean']:.1f} ± {r['inliers_std']:.1f}"
            
            p_m = r["precision_mean"] * 100.0
            p_ci = f"[{r['precision_ci'][0]*100.0:.1f}, {r['precision_ci'][1]*100.0:.1f}]"
            prec_str = f"{p_m:.1f}% {p_ci}"

            rec_m = r["recall_mean"] * 100.0
            rec_ci = f"[{r['recall_ci'][0]*100.0:.1f}, {r['recall_ci'][1]*100.0:.1f}]"
            rec_str = f"{rec_m:.1f}% {rec_ci}"

            f1_m = r["f1_mean"] * 100.0
            f1_ci = f"[{r['f1_ci'][0]*100.0:.1f}, {r['f1_ci'][1]*100.0:.1f}]"
            f1_str = f"{f1_m:.1f}% {f1_ci}"

            med = f"{r['med_err_mean']:.2f}" if r["med_err_mean"] != float("inf") else "inf"
            fails = f"{r['failures']}/30"
            if (30 - r['failures']) < 5:
                f1_str += " *(unreliable, n<5)*"
                prec_str += " *(unreliable, n<5)*"

            rt = f"{r['runtime_mean']:.3f}s"
            lines.append(f"| `{m}` | {n_m} | {inl} | {prec_str} | {rec_str} | {f1_str} | {med} | {fails} | {rt} |")
        lines.append("")

    # 2. Paired per-seed delta F1 table
    lines.append("#### Paired Per-Seed F1 Difference $\\Delta F1 = F1(\\text{sa\\_v3}) - F1(\\text{baseline})$ [95% Bootstrap CI]\n")
    lines.append("| Condition | vs. `sift_ratio_ransac` | vs. `sift_noratio_ransac` | vs. `candidate_ransac` | vs. `hungarian_dense` | vs. `hungarian_thresholded` |")
    lines.append("|---|---|---|---|---|---|")

    paired = data.get("paired_deltas", {})
    for cond, d_dict in paired.items():
        row_strs = []
        for base in ["sift_ratio_ransac", "sift_noratio_ransac", "candidate_ransac", "hungarian_dense", "hungarian_thresholded"]:
            info = d_dict.get(base, {})
            d_val = info.get("mean_delta", 0.0) * 100.0
            ci_low = info.get("ci_low", 0.0) * 100.0
            ci_high = info.get("ci_high", 0.0) * 100.0
            zero_in_ci = (ci_low <= 0.0 <= ci_high)
            star = " (CI contains 0)" if zero_in_ci else " *"
            cell = f"{d_val:+.1f}% [{ci_low:+.1f}, {ci_high:+.1f}]{star}"
            row_strs.append(cell)
        lines.append(f"| `{cond}` | " + " | ".join(row_strs) + " |")

    lines.append("\n*> Note: Asterisk (`*`) indicates statistically significant difference at 95% confidence level. Cells marked `(CI contains 0)` indicate no statistically significant difference.*")
    lines.append("")

    return "\n".join(lines)


def make_exact_optimum_table(json_path: Optional[Path] = None) -> str:
    """Table 4: Exact global optimum vs SA / True set on test seeds."""
    if json_path is None:
        json_path = RESULTS_DIR / "exact_optimum_test_seeds.json"
    if not json_path.exists():
        return f"> [!WARNING]\n> File `{json_path}` does not exist yet. Run exact optimum diagnostic first."

    with open(json_path) as f:
        data = json.load(f)

    commit = get_commit_hash()
    cmd = f"python3 quantum/diagnostics/make_tables.py --table exact_optimum"
    lines = [format_header("Table 4: Exact Global Optimum Diagnostic via HiGHS MILP (Seeds 200–229, 30 seeds)", cmd, commit)]

    lines.append("| Condition | Mean $M$ | Fraction $E(x_{sa}) == E(x_{exact})$ | Fraction $E(x_{true}) \\le E(x_{exact}) + 10^{-6}$ | Fraction $x_{exact} == x_{true}$ | Violations $E(x_{exact}) > E(x_{sa})$ |")
    lines.append("|---|---|---|---|---|---|")

    cond_data = data.get("conditions", {})
    for cond, r in cond_data.items():
        mean_m = r.get("mean_m", 0.0)
        sa_eq_opt = r.get("sa_matches_exact_frac", 0.0) * 100.0
        true_le_opt = r.get("true_le_exact_frac", 0.0) * 100.0
        opt_eq_true = r.get("exact_matches_true_frac", 0.0) * 100.0
        violations = r.get("violations_count", 0)

        lines.append(
            f"| `{cond}` | {mean_m:.1f} | {sa_eq_opt:.1f}% ({r.get('sa_matches_exact_count', 0)}/{r.get('n_seeds', 30)}) | "
            f"{true_le_opt:.1f}% ({r.get('true_le_exact_count', 0)}/{r.get('n_seeds', 30)}) | "
            f"{opt_eq_true:.1f}% ({r.get('exact_matches_true_count', 0)}/{r.get('n_seeds', 30)}) | "
            f"{violations} |"
        )
    lines.append("")

    return "\n".join(lines)


def make_real_data_table(json_path: Optional[Path] = None) -> str:
    """Table 5: Real data inspection and manifest status."""
    if json_path is None:
        json_path = RESULTS_DIR / "real_data_check.json"
    if not json_path.exists():
        return f"> [!WARNING]\n> File `{json_path}` does not exist yet. Run real data inspection first."

    with open(json_path) as f:
        data = json.load(f)

    commit = get_commit_hash()
    cmd = f"python3 quantum/diagnostics/make_tables.py --table real_data"
    lines = [format_header("Table 5: Real Data & Manifest Ground-Truth Inspection", cmd, commit)]

    lines.append("#### Manifest Pair Inspection (`data/pairs/manifest.jsonl`)")
    lines.append("| Pair ID | Manifest Product ID | Specified Ground Truth Path | Files on Local Disk? | Ground Truth Independent or Synthetic? |")
    lines.append("|---|---|---|---|---|")

    for pair in data.get("manifest_inspection", []):
        p_id = pair.get("pair_id", "unknown")
        prod = pair.get("product_id", "unknown")
        gt_path = pair.get("gt_path", "none")
        on_disk = "YES" if pair.get("files_on_disk", False) else "**NO (only .gitkeep present)**"
        indep = pair.get("gt_status", "Not present on disk")
        lines.append(f"| `{p_id}` | `{prod}` | `{gt_path}` | {on_disk} | {indep} |")
    lines.append("")

    test_runs = data.get("real_texture_eval", {})
    if test_runs:
        lines.append("#### Matcher Performance on Real Texture Image Pair (`real_texture_synthetic_warp`, 30 Test Seeds)")
        lines.append("| Method | Matches | Inliers | Precision (%) | Recall (%) | F1 (%) | Failures | Runtime (s) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for m, r in test_runs.items():
            lines.append(
                f"| `{m}` | {r.get('matches_mean', 0.0):.1f} | {r.get('inliers_mean', 0.0):.1f} | "
                f"{r.get('precision_mean', 0.0)*100.0:.1f}% | {r.get('recall_mean', 0.0)*100.0:.1f}% | "
                f"{r.get('f1_mean', 0.0)*100.0:.1f}% | {r.get('failures', 0)}/30 | {r.get('runtime_mean', 0.0):.3f}s |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Markdown tables from committed JSON results.")
    parser.add_argument("--table", choices=["hyperparameters", "attribution", "benchmark", "exact_optimum", "real_data", "all"], default="all")
    parser.add_argument("--out", type=str, default=None, help="Optional output markdown file path")
    args = parser.parse_args()

    tables = []
    if args.table in ("hyperparameters", "all"):
        tables.append(make_hyperparameter_table())
    if args.table in ("attribution", "all"):
        tables.append(make_attribution_table())
    if args.table in ("benchmark", "all"):
        tables.append(make_benchmark_table())
    if args.table in ("exact_optimum", "all"):
        tables.append(make_exact_optimum_table())
    if args.table in ("real_data", "all"):
        tables.append(make_real_data_table())

    output_text = "\n\n---\n\n".join(tables)
    if args.out:
        with open(args.out, "w") as f:
            f.write(output_text)
        print(f"Tables written to {args.out}")
    else:
        print(output_text)


if __name__ == "__main__":
    main()
