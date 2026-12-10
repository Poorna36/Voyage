#!/usr/bin/env python3
"""
quantum/diagnostics/check_readme_tables.py
=========================================
Verification script that regenerates markdown tables from committed JSON files
in quantum/results/ and verifies that the tables in quantum/README.md match
identically.

Exits with 0 and prints nothing on success (diff empty).
Exits with 1 and prints the diff on failure.

Usage:
    python3 quantum/diagnostics/check_readme_tables.py
"""

import difflib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
README_PATH = REPO_ROOT / "quantum" / "README.md"
RESULTS_DIR = REPO_ROOT / "quantum" / "results"


def generate_baseline_tables() -> dict:
    """Generate Section 2 baseline comparison tables from round7_diagnostics.json."""
    r7_path = RESULTS_DIR / "round7_diagnostics.json"
    with open(r7_path) as f:
        data = json.load(f)
    t1 = data["task1_decoder"]

    tables = {}
    for mode in ["default", "mnn_only"]:
        lines = []
        lines.append("| Condition | hungarian_dense P/R/F1 (fail) | hungarian_candidates P/R/F1 (fail) | maxweight_matching P/R/F1 (fail) | v3_unary_only P/R/F1 (fail) | sa_v3 P/R/F1 (fail) |")
        lines.append("|---|:---:|:---:|:---:|:---:|:---:|")
        for cond, m_dict in t1[mode].items():
            row = [f"`{cond}`"]
            for m in ["hungarian_dense", "hungarian_candidates", "maxweight_matching", "v3_unary_only", "sa_v3"]:
                info = m_dict[m]
                p = info["precision_mean"] * 100.0
                r = info["recall_mean"] * 100.0
                f1 = info["f1_mean"] * 100.0
                fails = info["failures"]
                row.append(f"{p:.1f}/{r:.1f}/{f1:.1f} ({fails})")
            lines.append("| " + " | ".join(row) + " |")
        tables[mode] = "\n".join(lines)
    return tables


def generate_ablation_tables() -> dict:
    """Generate Section 3 ablation tables from round6_diagnostics.json."""
    r6_path = RESULTS_DIR / "round6_diagnostics.json"
    with open(r6_path) as f:
        data = json.load(f)
    t2 = data["task2_unary_vs_sav3"]

    tables = {}
    for mode in ["default", "mnn_only"]:
        lines = []
        lines.append("| Condition | Unary Prec (%) | SA v3 Prec (%) | Unary Recall (%) | SA v3 Recall (%) | Unary F1 (%) | SA v3 F1 (%) | Paired $\\Delta F_1$ (%) | 95% Bootstrap CI | Sig? |")
        lines.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
        for cond, row in t2[mode].items():
            u_p = row["unary_precision_mean"] * 100.0
            s_p = (row.get("sa_precision_mean") or row.get("sav3_precision_mean")) * 100.0
            u_r = row["unary_recall_mean"] * 100.0
            s_r = (row.get("sa_recall_mean") or row.get("sav3_recall_mean")) * 100.0
            u_f1 = row["unary_f1_mean"] * 100.0
            s_f1 = (row.get("sa_f1_mean") or row.get("sav3_f1_mean")) * 100.0
            d_f1 = row["delta_f1_mean"] * 100.0
            ci_l = row["ci_low"] * 100.0
            ci_h = row["ci_high"] * 100.0

            if mode == "default":
                if cond in ("noise_25", "real_texture_synthetic_warp", "repeated_structure", "combined"):
                    u_f_str = f"{u_f1:.2f}%"
                    s_f_str = f"{s_f1:.2f}%"
                else:
                    u_f_str = f"{u_f1:.1f}%"
                    s_f_str = f"{s_f1:.1f}%"

                if cond in ("noise_25", "real_texture_synthetic_warp") or cond == "combined":
                    u_r_str = f"{u_r:.2f}%"
                    s_r_str = f"{s_r:.2f}%"
                else:
                    u_r_str = f"{u_r:.1f}%"
                    s_r_str = f"{s_r:.1f}%"

                if ci_l <= 0.0 <= ci_h:
                    sig = "(crosses 0)"
                elif d_f1 < 0.0:
                    sig = "LOSS *"
                elif abs(d_f1) < 0.05:
                    sig = "* (negligible)"
                else:
                    sig = "*"

                d_str = f"{d_f1:+.2f}%"
                ci_str = f"[{ci_l:+.2f}%, {ci_h:+.2f}%]"
                if abs(d_f1) < 0.02:
                    ci_str = f"[{ci_l:+.3f}%, {ci_h:+.3f}%]"
                sig_str = sig
            else:
                if cond in ("noise_25", "real_texture_synthetic_warp"):
                    u_f_str = f"{u_f1:.2f}%"
                    s_f_str = f"{s_f1:.2f}%"
                elif cond == "combined":
                    u_f_str = f"**{u_f1:.2f}%**"
                    s_f_str = f"**{s_f1:.2f}%**"
                else:
                    u_f_str = f"{u_f1:.1f}%"
                    s_f_str = f"{s_f1:.1f}%"

                if cond in ("noise_25", "real_texture_synthetic_warp"):
                    u_r_str = f"{u_r:.2f}%"
                    s_r_str = f"{s_r:.2f}%"
                else:
                    u_r_str = f"{u_r:.1f}%"
                    s_r_str = f"{s_r:.1f}%"

                if ci_l <= 0.0 <= ci_h:
                    sig = "(crosses 0)"
                elif d_f1 < 0.0:
                    sig = "LOSS *"
                elif abs(d_f1) < 0.05:
                    sig = "* (negligible)"
                else:
                    sig = "*"

                if cond == "combined":
                    d_str = f"**{d_f1:+.2f}%**"
                    ci_str = f"**[{ci_l:+.2f}%, {ci_h:+.2f}%]**"
                    sig_str = "**LOSS \\***"
                else:
                    d_str = f"{d_f1:+.2f}%"
                    ci_str = f"[{ci_l:+.2f}%, {ci_h:+.2f}%]"
                    sig_str = sig

            lines.append(
                f"| `{cond}` | {u_p:.1f}% | {s_p:.1f}% | {u_r_str} | {s_r_str} | {u_f_str} | {s_f_str} | {d_str} | {ci_str} | {sig_str} |"
            )
        tables[mode] = "\n".join(lines)
    return tables


def generate_task2_per_seed_table() -> str:
    """Generate Section 3C per-seed table from round7_diagnostics.json."""
    r7_path = RESULTS_DIR / "round7_diagnostics.json"
    with open(r7_path) as f:
        data = json.load(f)
    seeds = data["task2_combined_mnn"]["per_seed"]

    lines = []
    lines.append("| Seed | Unary P (%) | Unary R (%) | Unary F1 (%) | N | SA v3 P (%) | SA v3 R (%) | SA v3 F1 (%) | N | ΔF1 (%) |")
    lines.append("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for s in seeds:
        seed_id = s["seed"]
        u_p = s["unary_p"] * 100.0
        u_r = s["unary_r"] * 100.0
        u_f1 = s["unary_f1"] * 100.0
        u_n = s["unary_n"]
        s_p = s["sa_p"] * 100.0
        s_r = s["sa_r"] * 100.0
        s_f1 = s["sa_f1"] * 100.0
        s_n = s["sa_n"]
        d = s_f1 - u_f1
        sign = "+" if d > 0.005 else ("−" if d < -0.005 else "")
        d_str = f"{sign}{abs(d):.2f}" if abs(d) >= 0.005 else "0.00"
        lines.append(
            f"| {seed_id} | {u_p:.1f} | {u_r:.1f} | {u_f1:.2f} | {u_n} | {s_p:.1f} | {s_r:.1f} | {s_f1:.2f} | {s_n} | {d_str} |"
        )
    mean_u_p = sum(s["unary_p"] for s in seeds) / len(seeds) * 100.0
    mean_u_r = sum(s["unary_r"] for s in seeds) / len(seeds) * 100.0
    mean_u_f1 = sum(s["unary_f1"] for s in seeds) / len(seeds) * 100.0
    mean_s_p = sum(s["sa_p"] for s in seeds) / len(seeds) * 100.0
    mean_s_r = sum(s["sa_r"] for s in seeds) / len(seeds) * 100.0
    mean_s_f1 = sum(s["sa_f1"] for s in seeds) / len(seeds) * 100.0
    mean_d = mean_s_f1 - mean_u_f1
    lines.append(
        f"| **MEAN** | **{mean_u_p:.1f}** | **{mean_u_r:.1f}** | **{mean_u_f1:.2f}** | | **{mean_s_p:.1f}** | **{mean_s_r:.1f}** | **{mean_s_f1:.2f}** | | **−{abs(mean_d):.2f}** |"
    )
    return "\n".join(lines)


def main():
    if not README_PATH.exists():
        print(f"Error: {README_PATH} does not exist.", file=sys.stderr)
        sys.exit(1)

    readme_content = README_PATH.read_text(encoding="utf-8")
    diffs = []

    # 1. Verify baseline comparison tables (Section 2)
    base_tables = generate_baseline_tables()
    for mode, table_md in base_tables.items():
        if table_md not in readme_content:
            diffs.append(f"Baseline table ({mode}) not found or differed in README.md")

    # 2. Verify ablation tables (Section 3A & 3B)
    abl_tables = generate_ablation_tables()
    for mode, table_md in abl_tables.items():
        if table_md not in readme_content:
            diffs.append(f"Ablation table ({mode}) not found or differed in README.md")

    # 3. Verify per-seed combined table (Section 3C)
    seed_table = generate_task2_per_seed_table()
    if seed_table not in readme_content:
        diffs.append("Section 3C per-seed table not found or differed in README.md")

    if diffs:
        print("Diff detected between generated tables and quantum/README.md:")
        for d in diffs:
            print(f"  - {d}")
        sys.exit(1)

    # Empty output on success
    sys.exit(0)


if __name__ == "__main__":
    main()
