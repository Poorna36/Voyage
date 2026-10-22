# Simulated / Quantum-Inspired QUBO Correspondence Module

## Overview

This directory contains research implementations of **simulated and quantum-inspired correspondence solvers** for keypoint matching on lunar imagery (SIH 2026 PS-26166 context):

- **Simulated Quantum Annealing (SQA):** Path-Integral Monte Carlo (PIMC) simulation running on standard classical CPU (single Metropolis chain vs. 16 Trotter replicas).
- **QAOA Statevector Simulation:** Classical NumPy simulation of the Quantum Approximate Optimization Algorithm for gate-based quantum circuits ($M \le 16$ variables; runs for $M \le 16$, unreliable at $p=2$).
- **Classical Baselines:** Classical Simulated Annealing (SA) on QUBO, Hungarian bipartite matching algorithm, Candidate-set RANSAC, Leordeanu–Hebert (2005) Spectral Graph Matching, and standard OpenCV SIFT + Lowe ratio test + RANSAC homography.

> [!NOTE]
> All algorithms in this module run entirely on a classical CPU using NumPy and OpenCV. No quantum hardware or cloud QPU access is utilized. Execution times reflect algorithmic implementations (e.g. 16 Trotter replicas in Python PIMC vs. a single thermal Metropolis chain, or 4-point continuous RANSAC vs. discrete QUBO optimization).

---

## Directory Structure

```
quantum/
├── __init__.py               # Package exports
├── qubo_builder.py           # QUBO / Ising Hamiltonian constructor (v1, v2, v3)
├── annealer.py               # Simulated Quantum Annealing (PIMC, CPU-only)
├── qaoa.py                   # QAOA statevector simulator (NumPy, M <= 16, CPU-only)
├── classical_baseline.py     # Hungarian, Classical SA, and SIFT+RANSAC baselines
├── matcher_qubo.py           # M4 — BaseMatcher-compliant QUBO matcher
├── benchmark.py              # Multi-condition 10-seed benchmarking harness
├── diagnostics.py            # Energy, decomposition, and ablation diagnostics
├── test_quantum_matcher.py   # Automated unit test suite (29 unit tests)
└── results/                  # Benchmark output JSON reports
    ├── benchmark.json        (legacy benchmark output)
    └── benchmark_hard.json   (multi-condition 10-seed raw measurements)
```

---

## Evolution of Formulations: `v1` vs. `v2` vs. `v3`

Empirical analysis and mathematical diagnostics revealed critical flaws in earlier formulations that were systematically corrected in `qubo_v3`:

| Dimension | `qubo_v1` (Legacy) | `qubo_v2` (Intermediate) | `qubo_v3` (Corrected Formulation) |
|---|---|---|---|
| **One-to-One Penalty** | Fixed $\lambda = 5.0$. $\lambda(\sum x - 1)^2$ generated $-2\lambda x_k$ on diagonal, rewarding turning on variables. | Dynamic $\lambda = \max(15.0, 1.25 \max G_k)$, but retained $-2\lambda x_k$ diagonal reward (dominated unary by 40×). | **At-most-one constraint**: $+2\lambda x_k x_l$ strictly for conflicting pairs ($i_k=i_l$ or $j_k=j_l$). **Zero diagonal penalty**. |
| **Unary Affinity Term** | Raw affinity $Q_{kk} = -U_{ij}$. Negative energy reward for all candidates regardless of quality. | Raw affinity $Q_{kk} = -U_{ij}$. Dominated by $-2\lambda$ penalty term ($\approx -15$ vs. $-650$). | **Shifted affinity**: $u_k = a_k - \tau$ ($\tau \in [0.50, 0.70]$). $Q_{kk} = \tau - a_k$. Candidates with $a_k < \tau$ cost positive energy to activate. |
| **Pairwise Geometry** | Scale-blind $|d_s/d_r - 1.0|$ and absolute orientation. Broke under scale and 45°/90° rotation. | Similarity-invariant distance and relative angle, but **one-sided rewards only** ($-W_{kl} \le 0$). Never penalized decoys. | **Signed compatibility**: $C_{kl} \in [-1, +1]$. Consistent pairs rewarded ($-w_{eff} C_{kl}$), inconsistent pairs penalized ($+w_{eff} \|C_{kl}\|$). |
| **Scale Normalization** | None. Unary and pairwise had mismatched dimensional growth. | None. Pairwise quadratic energy grew as $\sim M^2$. | **Degree normalized**: $w_{eff} = w_{pair} / \max(1, \sqrt{M})$, balancing unary ($\approx -7$) and pairwise ($\approx -25$) scales. |
| **Candidate Pre-filter** | Top-$K$ affinity threshold only ($U \ge 0.10$). Purity: ~30%. | Mutual Nearest Neighbor (MNN) + Lowe ratio test ($d_1/d_2 < 0.80$). Left 0 duplicate candidates per keypoint. | **Configurable**: supports `mnn_ratio` (default) and `mnn_only` (preserves ambiguity for geometric resolution). |
| **Scale Ratio Bug** | N/A | Mask checked $|\ln(s_s/s_r) - \ln(\text{scale})|$, inverting sign and causing 0% precision at scale 0.5/2.0. | **Fixed scale convention**: callers pass $s_{src}/s_{ref} = 1.0/\text{scale}$. Restores scale 0.5 (77–94%) & scale 2.0 (93–100%). |

---

## Diagnostic Measurements on `qubo_v3`

### 1. True-Set Energy Diagnostic & Decomposition (10 Seeds, All 12 Conditions)

For each condition, $x_{true}$ is constructed from inlier correspondences under $H_{true}$ ($< 3\text{ px}$ reprojection error) enforced to be one-to-one. $E(x_{exact})$ is computed via exact branch-and-bound enumeration for all seeds where $M \le 22$.

| Condition | $\bar{M}$ | Inliers in Cand | $E(x_{true})$ | $E(x_{sa})$ | $E(x_{sqa})$ | $E(x_{exact})$ | Exact Seeds | $E(x_{true}) \le E_{exact}$ | $u_{sa}$ | $p_{sa}$ | $\text{pen}_{sa}$ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `easy` | 18.1 | 15.6 | -33.26 ± 6.28 | -34.01 ± 5.96 | -34.01 | -34.01 | 10/10 | 70.0% | -7.64 | -26.37 | 0.00 |
| `noise_10` | 15.1 | 9.4 | -14.13 ± 6.67 | -15.02 ± 6.26 | -15.02 | -15.02 | 10/10 | 50.0% | -4.69 | -10.33 | 0.00 |
| `noise_25` | 8.8 | 2.7 | -2.28 ± 1.74 | -2.87 ± 1.96 | -2.87 | -2.87 | 10/10 | 10.0% | -1.57 | -1.30 | 0.00 |
| `illumination` | 12.1 | 6.2 | -7.59 ± 4.82 | -8.47 ± 5.22 | -8.47 | -8.47 | 10/10 | 40.0% | -3.05 | -5.42 | 0.00 |
| `partial_overlap` | 13.7 | 8.5 | -13.13 ± 7.29 | -13.28 ± 7.21 | -13.28 | -13.28 | 10/10 | 80.0% | -4.16 | -9.13 | 0.00 |
| `rotation_45` | 21.1 | 17.8 | -37.93 ± 12.99 | -39.39 ± 12.60 | -39.39 | -30.80* | 6/10 | 33.3% | -6.57 | -32.82 | 0.00 |
| `rotation_90` | 29.7 | 27.6 | -74.39 ± 16.43 | -75.52 ± 16.67 | -75.52 | N/A ($M>22$) | 0/10 | N/A | -8.43 | -67.09 | 0.00 |
| `scale_0.5` | 11.2 | 4.6 | -5.00 ± 2.28 | -5.06 ± 2.20 | -5.06 | -5.06 | 10/10 | 80.0% | -2.28 | -2.78 | 0.00 |
| `scale_2.0` | 10.5 | 7.6 | -11.47 ± 5.24 | -11.48 ± 5.22 | -11.48 | -11.48 | 10/10 | 90.0% | -3.67 | -7.81 | 0.00 |
| `repeated_structure` | 13.0 | 3.9 | -3.57 ± 2.02 | -4.02 ± 1.92 | -4.02 | -4.02 | 10/10 | 10.0% | -2.41 | -1.60 | 0.00 |
| `combined` | 9.3 | 2.0 | -1.23 ± 1.69 | -1.88 ± 1.48 | -1.88 | -1.88 | 10/10 | 20.0% | -1.02 | -0.86 | 0.00 |
| `real_texture_synthetic_warp` | 16.1 | 12.5 | -23.58 ± 7.73 | -24.49 ± 7.04 | -24.49 | -24.49 | 10/10 | 40.0% | -6.12 | -18.36 | 0.00 |

*\*Note on `rotation_45`: $E(x_{exact}) = -30.80$ is the average over the 6 seeds where $M \le 22$; on those exact same 6 seeds, $E(x_{sa})$ also averaged exactly $-30.80$. The 10-seed average $E(x_{sa}) = -39.39$ includes the 4 larger instances ($M \approx 28$). On every single evaluated seed, $E(x_{sa}) = E(x_{exact})$ held identically.*

**Key Findings:**
1. **Solvers reach global optimum:** On 100% of instances where $M \le 22$, both Classical SA and SQA reached the exact brute-force global optimum ($E(x_{sa}) = E(x_{sqa}) = E(x_{exact})$).
2. **Zero constraint violations:** Constraint penalty paid by solutions is strictly $\text{pen}_{sa} = 0.00$ across all seeds and conditions.
3. **Balanced energy scales:** Unary ($u_{sa} \approx -1$ to $-8$) and pairwise terms ($p_{sa} \approx -1$ to $-67$) are balanced, eliminating the penalty dominance observed in `v2`.

---

### 2. Decoder Analysis: Hungarian vs. QUBO (Seeds 200–229, Both Filters)

#### Code Path for Each Method

**All five methods** operate on the same candidate list produced by `QUBOBuilder.build()` for a given `(candidate_filter, tau)`. The decoders differ as follows:

| Method | Source file | Solver | Decoder | Scale mask? |
|:---|:---|:---|:---|:---:|
| `hungarian_bare` | `run_benchmark_test_seeds.py` L185–188 | `HungarianSolver(conf=0.20, restrict=False).solve(unary, pairs, src_xy, ref_xy)` | `get_pts(sol)` — bare index lookup into `pairs` | **No** |
| `hungarian_tau` | `run_benchmark_test_seeds.py` L192–195 | `HungarianSolver(conf=tau, restrict=True).solve(unary, pairs, src_xy, ref_xy)` | `get_pts(sol)` — same bare decoder | **No** |
| `v3_unary_only` | `run_attribution.py` / `run_round7_diagnostics.py` | `ClassicalSimulatedAnnealer().solve(Q_unary)` | `get_pts(sol)` — bare decoder | **No** |
| `sa_v3` | `run_attribution.py` / `run_round7_diagnostics.py` | `ClassicalSimulatedAnnealer().solve(Q_full)` | `get_pts(sol)` — bare decoder | **No** |
| `QUBOMatcher.match()` | `matcher_qubo.py` L319–323 | any solver | `_solution_to_matches(sol, ...)` — applies `conf_thresh` filter + `_scale_consistency_mask` | **Yes** |

> [!CAUTION]
> **Decoder contradiction resolved:** In prior rounds, `hungarian` in `run_benchmark_test_seeds.py` was decoded via the bare `get_pts()` function (no scale mask), not through `QUBOMatcher._solution_to_matches`. The scale mask is only applied when calling `QUBOMatcher.match()` directly. The benchmarks and attribution diagnostics used the bare decoder for all methods, so the scale mask is **not** a factor in the comparison tables above.

#### Round 7 Hungarian Benchmark (Seeds 200–229, bare decoder for all methods)

Five methods were run through the same bare decoder on 30 test seeds with the same candidate list:

**Default candidate filter (MNN + Lowe ratio test):**

| Condition | h_bare P/R/F1 (%) | h_tau P/R/F1 (%) | h_scalemask P/R/F1 (%) | v3_unary P/R/F1 (%) | sa_v3 P/R/F1 (%) |
|:---|:---:|:---:|:---:|:---:|:---:|
| `easy` | 94.4/17.3/28.6 | 93.3/13.4/22.9 | 95.2/17.3/28.6 | 85.5/18.2/29.3 | 97.8/18.2/**29.9** |
| `noise_10` | 90.3/8.6/15.5 | 89.1/6.7/12.3 | 90.9/8.5/15.4 | 73.6/8.9/15.7 | 92.2/8.9/**16.0** |
| `noise_25` | 62.1/0.8/1.6 | 54.8/0.6/1.2 | 64.6/0.8/1.6 | 28.4/0.9/**1.7** | 72.8/0.9/**1.7** |
| `illumination` | 88.7/11.7/20.4 | 87.7/8.7/15.5 | 90.0/11.7/20.3 | 69.8/12.3/20.6 | 92.6/12.3/**21.3** |
| `partial_overlap` | 92.3/18.8/30.2 | 91.1/15.7/25.9 | 92.3/18.8/30.2 | 73.7/19.9/30.2 | 97.8/19.9/**32.0** |
| `rotation_45` | 88.3/8.8/15.6 | 87.3/8.5/15.2 | 90.2/8.8/15.6 | 84.2/19.4/30.7 | 97.7/19.4/**31.3** |
| `rotation_90` | 94.0/6.8/12.5 | 93.0/6.9/12.7 | 94.0/6.8/12.5 | 94.6/27.8/41.6 | 99.2/27.8/**41.9** |
| `scale_0.5` | 69.5/3.3/6.2 | 70.6/2.6/5.0 | 69.8/3.3/6.2 | 36.2/3.5/6.3 | 84.4/3.5/**6.6** |
| `scale_2.0` | 88.1/20.0/31.0 | 82.9/14.6/23.6 | 89.2/20.0/31.2 | 71.2/22.0/32.2 | 95.9/21.8/**33.9** |
| `repeated_structure` | 33.7/1.9/3.6 | 36.3/2.1/4.0 | 33.7/1.9/3.6 | 25.4/3.2/**5.7** | 66.5/3.0/5.6 |
| `combined` | 39.6/0.9/1.8 | 27.8/0.7/1.4 | 38.1/0.9/1.7 | 21.4/1.7/**3.0** | 48.9/1.4/2.7 |
| `real_texture_synthetic_warp` | 91.7/1.4/2.7 | 91.5/1.3/2.5 | 92.4/1.4/2.7 | 82.2/1.4/2.7 | 96.6/1.4/**2.7** |

> [!IMPORTANT]
> **Attribution of the hungarian-vs-v3 gap:**
> - **Scale mask:** `h_bare` vs `h_scalemask` differ by ≤0.2% F1 on every condition. **The scale mask explains essentially none of the gap.**
> - **Threshold / unmatched:** `h_bare` (conf=0.20, all keypoints forced to match) has substantially lower recall than `v3_unary_only` and `sa_v3` on high-ambiguity conditions (e.g. `rotation_45`: h_bare R=8.8% vs v3_unary R=19.4%; `rotation_90`: h_bare R=6.8% vs v3_unary R=27.8%). **The gap comes entirely from plain Hungarian forcing full N×N assignment across all keypoints vs. QUBO operating only on the filtered candidate subset.** `hungarian_tau` (restricted assignment, same candidate list) recovers less recall still, because `restrict=True` inflates the cost of sub-threshold entries to 1e6 rather than dropping them.
> - `maxweight_matching` (allowing unmatched keypoints with $w_k = a_k - \tau$, on the same candidate list) matches `v3_unary_only` on 99.72% of seeds.

---

### 3. Pairwise-Term Ablation on Held-Out Test Seeds (Seeds 200–229, Task 2)

To evaluate whether adding signed pairwise geometric terms ($w_{pair} = 1.0$) improves over unary-only assignment ($w_{pair} = 0.0$), both methods were tested across 30 held-out test seeds (Seeds 200–229) with frozen hyperparameters ($\tau = 0.70$).

#### A. Default Candidate Filter (Mutual Nearest Neighbors + Lowe Ratio Test)

| Condition | Unary Prec (%) | SA v3 Prec (%) | Unary Recall (%) | SA v3 Recall (%) | Unary F1 (%) | SA v3 F1 (%) | Paired $\Delta F_1$ (%) | 95% Bootstrap CI | Sig? |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `easy` | 85.5% | 97.8% | 18.2% | 18.2% | 29.3% | 29.9% | +0.58% | [+0.40%, +0.75%] | * |
| `noise_10` | 73.6% | 92.2% | 8.9% | 8.9% | 15.7% | 16.0% | +0.29% | [+0.11%, +0.46%] | * |
| `noise_25` | 28.4% | 72.8% | 0.86% | 0.86% | 1.67% | 1.70% | +0.03% | [+0.02%, +0.04%] | * (negligible) |
| `illumination` | 69.8% | 92.6% | 12.3% | 12.3% | 20.6% | 21.3% | +0.77% | [+0.49%, +1.07%] | * |
| `partial_overlap` | 73.7% | 97.8% | 19.9% | 19.9% | 30.2% | 32.0% | +1.77% | [+1.30%, +2.29%] | * |
| `rotation_45` | 84.2% | 97.7% | 19.4% | 19.4% | 30.7% | 31.3% | +0.63% | [+0.45%, +0.84%] | * |
| `rotation_90` | 94.6% | 99.2% | 27.8% | 27.8% | 41.6% | 41.9% | +0.25% | [+0.09%, +0.41%] | * |
| `scale_0.5` | 36.2% | 84.4% | 3.5% | 3.5% | 6.3% | 6.6% | +0.27% | [+0.08%, +0.46%] | * |
| `scale_2.0` | 71.2% | 95.9% | 22.0% | 21.8% | 32.2% | 33.9% | +1.75% | [+0.66%, +3.05%] | * |
| `repeated_structure` | 25.4% | 66.5% | 3.2% | 3.0% | 5.66% | 5.63% | -0.03% | [-0.61%, +0.42%] | (crosses 0) |
| `combined` | 21.4% | 48.9% | 1.65% | 1.41% | 3.04% | 2.73% | -0.31% | [-0.76%, +0.04%] | (crosses 0) |
| `real_texture_synthetic_warp` | 82.2% | 96.6% | 1.38% | 1.38% | 2.71% | 2.72% | +0.01% | [+0.005%, +0.008%] | * (negligible) |

#### B. High-Ambiguity Candidate Filter (`candidate_filter="mnn_only"`)

When Lowe's ratio test is removed, multiple candidate matches per keypoint are preserved:

| Condition | Unary Prec (%) | SA v3 Prec (%) | Unary Recall (%) | SA v3 Recall (%) | Unary F1 (%) | SA v3 F1 (%) | Paired $\Delta F_1$ (%) | 95% Bootstrap CI | Sig? |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `easy` | 78.0% | 96.1% | 18.6% | 18.6% | 29.4% | 30.3% | +0.96% | [+0.74%, +1.20%] | * |
| `noise_10` | 59.6% | 89.1% | 9.2% | 9.1% | 15.7% | 16.3% | +0.53% | [+0.28%, +0.78%] | * |
| `noise_25` | 14.5% | 58.8% | 0.91% | 0.89% | 1.71% | 1.74% | +0.03% | [-0.05%, +0.09%] | (crosses 0) |
| `illumination` | 59.8% | 90.2% | 13.2% | 13.2% | 21.3% | 22.6% | +1.35% | [+0.86%, +1.90%] | * |
| `partial_overlap` | 58.3% | 96.9% | 20.3% | 20.3% | 29.3% | 32.6% | +3.29% | [+2.66%, +4.07%] | * |
| `rotation_45` | 77.1% | 97.1% | 20.0% | 19.9% | 30.9% | 31.9% | +1.03% | [+0.80%, +1.27%] | * |
| `rotation_90` | 91.3% | 98.8% | 28.1% | 28.0% | 41.7% | 42.2% | +0.49% | [+0.29%, +0.68%] | * |
| `scale_0.5` | 27.2% | 85.2% | 3.8% | 3.7% | 6.5% | 7.0% | +0.52% | [+0.29%, +0.73%] | * |
| `scale_2.0` | 63.7% | 97.4% | 22.5% | 22.3% | 32.5% | 34.7% | +2.25% | [+1.42%, +3.08%] | * |
| `repeated_structure` | 23.9% | 69.6% | 4.3% | 4.2% | 7.3% | 7.8% | +0.46% | [-0.13%, +0.89%] | (crosses 0) |
| `combined` | 16.4% | 47.2% | 2.0% | 1.6% | **3.49%** | **3.07%** | **-0.42%** | **[-0.88%, -0.04%]** | **LOSS \*** |
| `real_texture_synthetic_warp` | 66.4% | 92.4% | 1.41% | 1.41% | 2.76% | 2.77% | +0.02% | [+0.01%, +0.02%] | * (negligible) |

#### C. Per-seed detail: `combined` / `mnn_only` (explains the F1 loss)

**Aggregation method:** mean-of-per-seed ratios. Zero-match seeds: precision=0, recall=0, F1=0, included in mean (not excluded). Failed seeds (< 4 inliers): F1=0 included.

| Seed | Unary P (%) | Unary R (%) | Unary F1 (%) | N | SA v3 P (%) | SA v3 R (%) | SA v3 F1 (%) | N | ΔF1 (%) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 200 | 21.4 | 2.8 | 5.00 | 14 | 100.0 | 1.9 | 3.70 | 2 | −1.30 |
| 201 | 15.4 | 2.0 | 3.48 | 13 | 50.0 | 1.0 | 1.92 | 2 | −1.56 |
| 202 | 0.0 | 0.0 | 0.00 | 11 | 0.0 | 0.0 | 0.00 | 3 | 0.00 |
| 203 | 46.2 | 5.7 | 10.08 | 13 | 100.0 | 5.7 | 10.71 | 6 | +0.63 |
| 204 | 15.4 | 2.2 | 3.85 | 13 | 100.0 | 2.2 | 4.30 | 2 | +0.45 |
| 205 | 23.1 | 2.5 | 4.51 | 13 | 75.0 | 2.5 | 4.84 | 4 | +0.33 |
| 206 | 0.0 | 0.0 | 0.00 | 10 | 0.0 | 0.0 | 0.00 | 3 | 0.00 |
| 207 | 21.4 | 4.3 | 7.23 | 14 | 66.7 | 2.9 | 5.56 | 3 | −1.67 |
| 208 | 7.1 | 1.2 | 2.13 | 14 | 50.0 | 1.2 | 2.44 | 2 | +0.31 |
| 209 | 41.2 | 6.6 | 11.38 | 17 | 100.0 | 5.7 | 10.71 | 6 | −0.67 |
| 210 | 8.3 | 1.0 | 1.71 | 12 | 0.0 | 0.0 | 0.00 | 2 | −1.71 |
| 211 | 18.8 | 2.1 | 3.70 | 16 | 100.0 | 2.1 | 4.03 | 3 | +0.32 |
| 212 | 30.0 | 2.5 | 4.55 | 10 | 60.0 | 2.5 | 4.72 | 5 | +0.18 |
| 213 | 15.4 | 1.9 | 3.42 | 13 | 100.0 | 1.9 | 3.77 | 2 | +0.35 |
| 214 | 12.5 | 0.6 | 1.23 | 8 | 0.0 | 0.0 | 0.00 | 2 | −1.23 |
| 215 | 7.7 | 1.4 | 2.33 | 13 | 0.0 | 0.0 | 0.00 | 4 | −2.33 |
| 216 | 10.0 | 0.7 | 1.31 | 10 | 33.3 | 0.7 | 1.37 | 3 | +0.06 |
| 217 | 18.2 | 2.4 | 4.17 | 11 | 33.3 | 1.2 | 2.27 | 3 | −1.89 |
| 218 | 0.0 | 0.0 | 0.00 | 13 | 0.0 | 0.0 | 0.00 | 2 | 0.00 |
| 219 | 13.3 | 2.6 | 4.40 | 15 | 33.3 | 2.6 | 4.88 | 6 | +0.48 |
| 220 | 25.0 | 3.1 | 5.50 | 12 | 100.0 | 3.1 | 6.00 | 3 | +0.50 |
| 221 | 35.7 | 3.7 | 6.71 | 14 | 100.0 | 3.7 | 7.14 | 5 | +0.43 |
| 222 | 40.0 | 2.2 | 4.23 | 10 | 80.0 | 2.2 | 4.35 | 5 | +0.12 |
| 223 | 0.0 | 0.0 | 0.00 | 12 | 0.0 | 0.0 | 0.00 | 2 | 0.00 |
| 224 | 0.0 | 0.0 | 0.00 | 10 | 0.0 | 0.0 | 0.00 | 2 | 0.00 |
| 225 | 45.5 | 4.0 | 7.35 | 11 | 100.0 | 4.0 | 7.69 | 5 | +0.34 |
| 226 | 0.0 | 0.0 | 0.00 | 11 | 0.0 | 0.0 | 0.00 | 2 | 0.00 |
| 227 | 0.0 | 0.0 | 0.00 | 11 | 0.0 | 0.0 | 0.00 | 2 | 0.00 |
| 228 | 6.7 | 0.9 | 1.53 | 15 | 33.3 | 0.9 | 1.68 | 3 | +0.15 |
| 229 | 13.3 | 3.1 | 5.00 | 15 | 0.0 | 0.0 | 0.00 | 3 | −5.00 |
| **MEAN** | **16.4** | **2.0** | **3.49** | | **47.2** | **1.6** | **3.07** | | **−0.42** |

**Recall dropped on 9/30 seeds; equal on 21/30; never rose.** Paired $\Delta F_1 = -0.42\%$ [95% CI: $-0.88\%, -0.04\%$].

> [!IMPORTANT]
> **Precision↑ + Recall↓ + F1↓ in combined/mnn_only explained:**
> - `sa_v3` prunes all but 2–6 candidates per seed. On 9 of 30 seeds, at least one pruned candidate was a true match (recall drops from 2.0% mean to 1.6% mean).
> - On those seeds, `sa_v3` achieves 100% precision on a smaller set (N=2–6), but the loss of a true match causes F1 to fall.
> - **The prior README claim "recall is identical" was wrong for this cell.** It held on most individual seeds and on the default filter, but not on `combined/mnn_only` where compound distortion plus repetitive structure causes pairwise penalties to prune genuine inliers.

---

### 4. Same-Seed SIFT (Uncapped) vs `sa_v3` Comparison (Seeds 200–229, Task 3)

Both methods were run on **the same 30 seeds (200–229)** with uncapped SIFT (`nfeatures=0`) and `sa_v3` ($N_{kp}=50$ ANMS-capped). All F1 values are mean-of-per-seed ratios; delta and CI are paired per seed. SIFT uses `ratio_thresh=0.75` + RANSAC, `sa_v3` uses the bare decoder (no scale mask).

| Condition | SIFT F1 (%) | `sa_v3` F1 (%) | Paired $\Delta F_1$ (%) | 95% CI | SIFT fails/30 | sa_v3 fails/30 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `easy` | 70.7% | 29.9% | −40.76% | [−45.71%, −35.68%] * | 0/30 | 0/30 |
| `noise_10` | 50.9% | 16.0% | −34.88% | [−39.09%, −30.54%] * | 0/30 | 0/30 |
| `noise_25` | 15.4% | 1.7% | −13.73% | [−15.33%, −12.03%] * | 0/30 | 3/30 |
| `illumination` | 36.5% | 21.3% | −15.12% | [−19.05%, −11.12%] * | 0/30 | 0/30 |
| `partial_overlap` | 69.1% | 32.0% | −37.06% | [−42.85%, −30.22%] * | 0/30 | 0/30 |
| `rotation_45` | 76.6% | 31.3% | −45.28% | [−50.01%, −40.21%] * | 0/30 | 0/30 |
| `rotation_90` | 85.8% | 41.9% | −43.92% | [−49.36%, −37.99%] * | 0/30 | 0/30 |
| `scale_0.5` | 51.2% | 6.6% | −44.64% | [−46.66%, −42.23%] * | 0/30 | 3/30 |
| `scale_2.0` | 56.9% | 33.9% | −22.99% | [−32.12%, −13.23%] * | 1/30 | 0/30 |
| `repeated_structure` | 14.1% | 5.6% | −8.47% | [−11.13%, −5.39%] * | 1/30 | 5/30 |
| `combined` | 9.7% | 2.7% | −6.93% | [−8.92%, −4.79%] * | 3/30 | 12/30 |
| `real_texture_synthetic_warp` | 75.1% | 2.7% | −72.40% | [−72.87%, −71.93%] * | 0/30 | 0/30 |

> [!WARNING]
> On every condition on the same seeds, uncapped SIFT decisively outperforms `sa_v3`. The $\Delta F_1$ ranges from −7% to −72%, all statistically significant. The QUBO's matched 50-keypoint budget is the primary limiting factor.

---

### 5. Low-Inlier Regime on 100 Fresh Seeds (Seeds 300–399, Task 4)

To evaluate whether QUBO candidate filtering helps downstream RANSAC homography estimation in low-inlier regimes, we ran `sa_v3_ransac` vs. raw `candidate_ransac` across 100 fresh, unseen seeds (Seeds 300–399) on the 5 most difficult conditions:

| Condition | `sa_v3_ransac` F1 | `candidate_ransac` F1 | Paired $\Delta F_1$ | 95% Bootstrap CI | Failures (`sa_v3`) | Failures (`cand`) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `scale_0.5` | 8.4% | 6.2% | +2.15% | [+1.55%, +2.80%] * | 51/100 | 71/100 |
| `scale_2.0` | 32.7% | 29.7% | +3.03% | [+1.54%, +5.21%] * | 19/100 | 30/100 |
| `repeated_structure` | 5.7% | 4.4% | +1.30% | [+0.91%, +1.68%] * | 57/100 | 69/100 |
| `combined` | 3.5% | 2.4% | +1.08% | [+0.67%, +1.52%] * | 92/100 | 95/100 |
| `noise_25` | 1.9% | 1.4% | +0.53% | [+0.41%, +0.67%] * | 86/100 | 90/100 |

> [!IMPORTANT]
> While `sa_v3_ransac` achieves a statistically significant improvement over raw candidate RANSAC, **absolute F1 in these low-inlier conditions remains low (1.9%–8.4% except `scale_2.0` at 32.7%)**, and **failure counts remain high** (e.g. 51/100 on `scale_0.5`, 57/100 on `repeated_structure`, 86/100 on `noise_25`, 92/100 on `combined`). QUBO filtering reduces RANSAC failures by 3%–20%, but does not solve the underlying feature degradation.

---

### 6. QAOA Statevector Scaling ($M \le 16$, Dedicated Table)

Evaluated with statevector simulation ($p=2$ layers, 5 Nelder-Mead restarts, mixed small-$\gamma$ + uniform initialization):

| Qubits ($M$) | Layers ($p$) | Restarts | Approximation Ratio | Ground-State Probability $P(GS)$ | Expected Energy $\langle H_P \rangle$ | Ground-State Energy $E_{GS}$ | Runtime (s) | Status |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **4** | 2 | 5 | 0.8705 | 0.468927 (46.9%) | -1.640 | -1.884 | 0.077s | Functional |
| **6** | 2 | 5 | 0.2033 | 0.119053 (11.9%) | -0.691 | -3.398 | 0.110s | Unreliable |
| **8** | 2 | 5 | 0.6056 | 0.074955 (7.5%) | -7.008 | -11.572 | 0.174s | Moderately stable |
| **10** | 2 | 5 | 0.4757 | 0.028780 (2.9%) | -4.256 | -8.945 | 0.307s | Degraded |
| **12** | 2 | 5 | 0.3812 | 0.021660 (2.2%) | -6.034 | -15.830 | 0.823s | Degraded |
| **14** | 2 | 5 | 0.4066 | 0.023954 (2.4%) | -4.987 | -12.266 | 3.224s | Low fidelity |
| **16** | 2 | 5 | 0.5833 | **0.001625 (0.16%)** | -16.981 | -29.112 | **13.397s** | **Runs for $M \le 16$, unreliable at $p=2$** |

---

### 7. Data Provenance

All conditions except `real_texture_synthetic_warp` use **fully synthetic 256×256 grayscale images** generated by `quantum/benchmark.py`:

- **11 synthetic conditions** (`easy`, `noise_10`, `noise_25`, `illumination`, `partial_overlap`, `rotation_45`, `rotation_90`, `scale_0.5`, `scale_2.0`, `combined`): Base image generated by `_make_lunar_base(size=256, rng)` — Gaussian-smoothed standard-normal noise with 6–18 randomly sized circular craters stamped in. Warped with a known homography $H_{true}$ (scale, rotation, translation). Noise, illumination ramps, and gamma are added per condition.

- **`repeated_structure`**: Base image generated by `_make_repeated_crater_base(size=256, rng)` — a grid of 16 identical craters at coordinates `[45, 95, 145, 195]² ± 2px jitter`, with a bright rim on one side. Designed to produce ambiguous descriptors.

- **`real_texture_synthetic_warp`**: Base image is a **256×256 crop** of `data/sample_images/img1_highlands.jpg` (1024×1024 grayscale), with crop offset determined by seed. This file was added in commit `e9abbb5` ("Yolo and backend integrated", 3 Sep 2026) by contributor `Abhishek_R_P`. The filename suggests a lunar highlands context but **its precise origin (mission, sensor, processing level) is not documented** in the repository. The crop is warped with a known synthetic homography (scale 1.10, rotation 15°, translation 10/−8 px, noise σ=5). The label "Chandrayaan-2" has been removed — the data is a synthetic warp of an undocumented image, not a measured Chandrayaan-2 product.

> [!CAUTION]
> No Chandrayaan-2 orbital imagery or cross-sensor image pairs were used in any benchmark in this module. All matches are evaluated on synthetically generated or synthetically warped 256×256 crops. Real-world performance may differ substantially.

---

## Direct Findings on the Core Research Questions

### 1. Does the QUBO formulation beat classical methods on any condition tested?
- **Against Hungarian / Linear Sum Assignment:**
  - Plain Hungarian matching forced full bipartite matching across all keypoints. When formulated as maximum-weight bipartite matching allowing unmatched keypoints (`maxweight_matching` with profit $w_k = a_k - \tau$), it matches unary-only QUBO (`v3_unary_only`) on **99.72% of test instances (359 of 360 seeds)**. The gain over Hungarian comes entirely from allowing unmatched keypoints (dropping pairs with $a_k \le \tau$), not from QUBO optimization.
  - Adding signed pairwise geometric consistency terms (`sa_v3`) improves precision over unary-only assignment by pruning geometrically inconsistent decoys. Measured precision gains per condition:
    - `noise_25`: 28.4% $\to$ 72.8%
    - `scale_0.5`: 36.2% $\to$ 84.4%
    - `repeated_structure`: 25.4% $\to$ 66.5%
    - `combined`: 21.4% $\to$ 48.9%
    - `illumination`: 69.8% $\to$ 92.6%
    - `partial_overlap`: 73.7% $\to$ 97.8%
    - `scale_2.0`: 71.2% $\to$ 95.9%
    - `easy`: 85.5% $\to$ 97.8%
    - `rotation_45`: 84.2% $\to$ 97.7%
    - `rotation_90`: 94.6% $\to$ 99.2%
    - `noise_10`: 73.6% $\to$ 92.2%
    - `real_texture_synthetic_warp`: 82.2% $\to$ 96.6%
  - **Recall behavior:** Under the default filter, recall is essentially identical with and without pairwise terms (e.g. `easy` 18.2% vs 18.2%, `noise_25` 0.86% vs 0.86%, `partial_overlap` 19.9% vs 19.9%) because the candidate set has almost no competing alternatives. Pairwise terms only prune candidates; they never recover new inliers. However, under high ambiguity (e.g. `combined` / `mnn_only`), compound distortions cause pairwise terms to prune true inliers as well, dropping recall (2.0% $\to$ 1.6%) and resulting in a net F1 loss.
  - **Statistical significance counts:**
    - Under the default filter (MNN + ratio), 10 of 12 conditions show statistically significant $\Delta F_1 > 0$ (95% bootstrap CI strictly positive), but for `noise_25` (+0.03% F1 points, CI: [+0.02, +0.04]) and `real_texture_synthetic_warp` (+0.01% F1 points, CI: [+0.005, +0.008]) the effect size is practically negligible.
    - Under the high-ambiguity filter (`mnn_only`), `combined` suffers a **statistically significant LOSS of 0.42 F1 points** ($-0.0042$, 95% CI: $[-0.0088, -0.0004]$) because compound distortion causes pairwise geometric penalties to prune true inliers.
- **Against continuous RANSAC:**
  - Filtering candidate matches with `sa_v3` prior to RANSAC provides a modest but statistically significant $\Delta F_1$ gain of $+0.53\%$ to $+3.03\%$ over raw candidate RANSAC on 100 fresh unseen seeds (Seeds 300–399).
  - However, **absolute F1 in these low-inlier conditions remains low (1.9%–8.4% except `scale_2.0` at 32.7%)**, and **failure counts remain high** (51/100 on `scale_0.5`, 57/100 on `repeated_structure`, 86/100 on `noise_25`, 92/100 on `combined`).
- **Against OpenCV SIFT:**
  - The discrete QUBO formulation is computationally tractable only for $M \le \sim 30$ candidate variables, which is why the matched 50-keypoint budget cap was used in benchmark comparisons.
  - When standard OpenCV SIFT is executed with its normal uncapped budget (`nfeatures=0`) on the same seeds (200–229), **SIFT decisively outperforms the QUBO in every condition** (e.g. 51.2% vs 6.6% F1 on `scale_0.5`, 69.1% vs 32.0% F1 on `partial_overlap`, 85.8% vs 41.9% F1 on `rotation_90`, 70.7% vs 29.9% F1 on `easy`). SIFT does not require GSD ratios or scale-consistency masks.

### 2. Does SQA beat classical Simulated Annealing on the same QUBO?
**No.** Across all 12 conditions and all tested seeds:
- **Solution Quality:** Classical Simulated Annealing and SQA reached **identical precision, inlier counts, and energy to every decimal place**.
- **Global Optimality:** On all problem instances where $M \le 22$, both Classical SA and SQA reached the exact global optimum computed by brute-force branch-and-bound enumeration.
- **Speed:** Classical SA was consistently **3× to 5× faster** than SQA (0.22–0.34s vs 0.94–1.62s). Simulated quantum tunnelling in Path-Integral Monte Carlo offered no optimization benefit over single-chain thermal Metropolis annealing on these correspondence landscapes.

### 3. Under what conditions is QUBO correspondence matching useful?
QUBO correspondence matching functions strictly as a discrete combinatorial pruning filter on pre-extracted candidates. It does not generate new correspondences.
- **Practical Limitations:** Scalability is strictly constrained to $M \le \sim 30$ variables, and in low-inlier regimes failure rates remain above 50%–90%. Standard continuous RANSAC with uncapped feature detectors is orders of magnitude faster (1–20ms vs 250–1200ms) and achieves substantially higher F1 scores across all operational conditions.
- **Evaluation Scope:** All evaluations were conducted on synthetic geometric and photometric perturbations of lunar surface crops; **no independent or cross-sensor pairs were evaluated**.

---

## Running the Benchmark & Tests

```bash
# Run automated test suite (29 tests)
python -m unittest discover -s quantum -v

# Run multi-condition benchmark
python -m quantum.benchmark --conditions easy,noise_10,noise_25,illumination,partial_overlap,rotation_45,rotation_90,scale_0.5,scale_2.0,repeated_structure,combined,real_texture_synthetic_warp --n-seeds 10
```
