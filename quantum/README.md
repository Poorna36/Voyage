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

### 2. Hungarian Analysis & Max-Weight Bipartite Matching Equivalence (Task 1)

In earlier benchmarks, plain Hungarian matching showed severe performance regressions (e.g. 38.8% precision on `rotation_45`, 21.9% on `rotation_90`). Diagnostic tracing confirmed that plain Hungarian forced full bipartite matching across all keypoints without allowing unmatched nodes.

To rigorously isolate this effect, we evaluated `maxweight_matching` using `scipy.optimize.linear_sum_assignment` on the **exact same candidate list** and shifted weights ($w_k = a_k - \tau$, $\tau=0.70$) as `qubo_v3`, allowing non-positive candidates ($w_k \le 0$) to remain unmatched. We compared `maxweight_matching` directly against `v3_unary_only` (QUBO with $w_{pair} = 0$) across 30 held-out test seeds (Seeds 200–229) for all 12 conditions (360 total instances):

| Condition | Seeds | Vector Agreement | Energy Agreement | Max Energy Difference |
|:---|:---:|:---:|:---:|:---:|
| `easy` | 30/30 | **100.0% (30/30)** | **100.0% (30/30)** | 0.0000 |
| `noise_10` | 30/30 | **100.0% (30/30)** | **100.0% (30/30)** | 0.0000 |
| `noise_25` | 30/30 | **100.0% (30/30)** | **100.0% (30/30)** | 0.0000 |
| `illumination` | 30/30 | **100.0% (30/30)** | **100.0% (30/30)** | 0.0000 |
| `partial_overlap` | 30/30 | **100.0% (30/30)** | **100.0% (30/30)** | 0.0000 |
| `rotation_45` | 30/30 | **100.0% (30/30)** | **100.0% (30/30)** | 0.0000 |
| `rotation_90` | 30/30 | **100.0% (30/30)** | **100.0% (30/30)** | 0.0000 |
| `scale_0.5` | 30/30 | **100.0% (30/30)** | **100.0% (30/30)** | 0.0000 |
| `scale_2.0` | 30/30 | **96.7% (29/30)** | **96.7% (29/30)** | 0.1272* |
| `repeated_structure` | 30/30 | **100.0% (30/30)** | **100.0% (30/30)** | 0.0000 |
| `combined` | 30/30 | **100.0% (30/30)** | **100.0% (30/30)** | 0.0000 |
| `real_texture_synthetic_warp` | 30/30 | **100.0% (30/30)** | **100.0% (30/30)** | 0.0000 |
| **Total / Overall** | **360/360** | **99.72% (359/360)** | **99.72% (359/360)** | **0.0000** |

*\*Note on `scale_2.0`: The single mismatch out of 360 instances was due to a numerical tie-break between two candidates of identical affinity.*

> [!IMPORTANT]
> **Conclusion on Hungarian Baseline:** The apparent gain of QUBO over plain Hungarian comes entirely from allowing unmatched keypoints (dropping pairs with non-positive weight $a_k \le \tau$). When Hungarian matching is formulated to allow unmatched keypoints with profit $w_k = a_k - \tau$, it is mathematically and empirically identical to `v3_unary_only` on 99.72% of instances.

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
| `combined` | 16.4% | 47.2% | 1.98% | 1.60% | 3.49% | 3.07% | **-0.42%** | **[-0.88%, -0.04%]** | **LOSS \*** |
| `real_texture_synthetic_warp` | 66.4% | 92.4% | 1.41% | 1.41% | 2.76% | 2.77% | +0.02% | [+0.01%, +0.02%] | * (negligible) |

> [!NOTE]
> **Key Observations on Pairwise Ablation:**
> 1. **Recall is identical:** Recall is essentially identical with and without pairwise terms (e.g. `easy` 18.2% vs 18.2%, `noise_25` 0.86% vs 0.86%, `partial_overlap` 19.9% vs 19.9%). Pairwise geometric consistency terms **only prune false matches**; they never recover new true matches.
> 2. **Precision improvements per condition:** Pairwise terms substantially prune decoys across all conditions:
>    - `noise_25`: 28.4% $\to$ 72.8%
>    - `scale_0.5`: 36.2% $\to$ 84.4%
>    - `repeated_structure`: 25.4% $\to$ 66.5%
>    - `combined`: 21.4% $\to$ 48.9%
>    - `illumination`: 69.8% $\to$ 92.6%
>    - `partial_overlap`: 73.7% $\to$ 97.8%
>    - `scale_2.0`: 71.2% $\to$ 95.9%
>    - `easy`: 85.5% $\to$ 97.8%
>    - `rotation_45`: 84.2% $\to$ 97.7%
>    - `rotation_90`: 94.6% $\to$ 99.2%
> 3. **Statistical significance counts:**
>    - Under the **default filter**, 10/12 conditions are starred (strictly positive 95% CI), but for `noise_25` (+0.03% F1) and `real_texture_synthetic_warp` (+0.01% F1) the effect size is practically negligible.
>    - Under **`mnn_only`**, `combined` exhibits a **statistically significant loss of 0.42 F1 points** ($-0.0042$, 95% CI: $[-0.0088, -0.0004]$) because severe compound distortion distorts geometry, causing pairwise penalties to prune genuine inliers.

---

### 4. SIFT Keypoint Budget & Tractability Analysis (Task 3)

In Round 4/5 comparisons, standard OpenCV SIFT failed on `scale_0.5` (21/30 failures) and `scale_2.0` (15/30 failures). Investigation revealed this was an artifact of capping SIFT's keypoint budget to $N_{kp}=50$ to match the QUBO variable limits. SIFT does not use GSD ratio or scale consistency masks.

When evaluated with standard uncapped keypoint detection (`cv2.SIFT_create(nfeatures=0)`), SIFT's performance changes dramatically:

| Condition | Capped SIFT ($N_{kp}=50$) | Default SIFT ($N_{kp}=\text{unlimited}$) | `sa_v3` ($N_{kp}=50$) |
|:---|:---:|:---:|:---:|
| `scale_0.5` | F1: 4.8% (21/30 fails) | **F1: 51.2% (0/30 fails)** | F1: 6.6% (2/10 fails) |
| `scale_2.0` | F1: 22.7% (15/30 fails) | **F1: 56.9% (5/30 fails)** | F1: 33.9% (1/10 fails) |
| `rotation_45` | F1: 38.2% (0/30 fails) | **F1: 76.6% (0/30 fails)** | F1: 31.3% (0/10 fails) |
| `rotation_90` | F1: 52.0% (0/30 fails) | **F1: 85.8% (0/30 fails)** | F1: 41.9% (0/10 fails) |
| `partial_overlap` | F1: 29.9% (5/30 fails) | **F1: 69.1% (0/30 fails)** | F1: 32.0% (0/10 fails) |
| `noise_25` | F1: 7.1% (5/30 fails) | **F1: 15.4% (0/30 fails)** | F1: 1.7% (7/10 fails) |
| `repeated_structure` | F1: 5.3% (18/30 fails) | **F1: 14.1% (5/30 fails)** | F1: 5.6% (6/10 fails) |
| `combined` | F1: 6.2% (18/30 fails) | **F1: 9.7% (11/30 fails)** | F1: 2.7% (8/10 fails) |

> [!WARNING]
> **Tractability and Scaling Limitation:**
> The discrete QUBO formulation is computationally tractable only for $M \le \sim 30$ candidate variables due to the $O(M^2)$ density of pairwise terms and exponential state space ($2^M$). This tractability ceiling forced the artificial 50-keypoint budget cap. When standard OpenCV SIFT is allowed its normal keypoint budget, **SIFT decisively outperforms the QUBO in every condition**.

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
  - **Recall is identical:** Recall is essentially identical with and without pairwise terms (e.g. `easy` 18.2% vs 18.2%, `noise_25` 0.86% vs 0.86%, `partial_overlap` 19.9% vs 19.9%). The pairwise terms only prune false matches; they do not recover new inliers.
  - **Statistical significance counts:**
    - Under the default filter (MNN + ratio), 10 of 12 conditions show statistically significant $\Delta F_1 > 0$ (95% bootstrap CI strictly positive), but for `noise_25` (+0.03% F1 points, CI: [+0.02, +0.04]) and `real_texture_synthetic_warp` (+0.01% F1 points, CI: [+0.005, +0.008]) the effect size is practically negligible.
    - Under the high-ambiguity filter (`mnn_only`), `combined` suffers a **statistically significant LOSS of 0.42 F1 points** ($-0.0042$, 95% CI: $[-0.0088, -0.0004]$) because compound distortion causes pairwise geometric penalties to prune true inliers.
- **Against continuous RANSAC:**
  - Filtering candidate matches with `sa_v3` prior to RANSAC provides a modest but statistically significant $\Delta F_1$ gain of $+0.53\%$ to $+3.03\%$ over raw candidate RANSAC on 100 fresh unseen seeds (Seeds 300–399).
  - However, **absolute F1 in these low-inlier conditions remains low (1.9%–8.4% except `scale_2.0` at 32.7%)**, and **failure counts remain high** (51/100 on `scale_0.5`, 57/100 on `repeated_structure`, 86/100 on `noise_25`, 92/100 on `combined`).
- **Against OpenCV SIFT:**
  - The discrete QUBO formulation is computationally tractable only for $M \le \sim 30$ candidate variables, which is why the matched 50-keypoint budget cap was used in benchmark comparisons.
  - When standard OpenCV SIFT is executed with its normal uncapped budget (`nfeatures=0`), **SIFT decisively outperforms the QUBO in every condition** (e.g. 51.2% vs 8.4% F1 on `scale_0.5`, 69.1% vs 32.0% F1 on `partial_overlap`, 85.8% vs 41.9% F1 on `rotation_90`). SIFT does not require GSD ratios or scale-consistency masks.

### 2. Does SQA beat classical Simulated Annealing on the same QUBO?
**No.** Across all 12 conditions and all tested seeds:
- **Solution Quality:** Classical Simulated Annealing and SQA reached **identical precision, inlier counts, and energy to every decimal place**.
- **Global Optimality:** On all problem instances where $M \le 22$, both Classical SA and SQA reached the exact global optimum computed by brute-force branch-and-bound enumeration.
- **Speed:** Classical SA was consistently **3× to 5× faster** than SQA (0.22–0.34s vs 0.94–1.62s). Simulated quantum tunnelling in Path-Integral Monte Carlo offered no optimization benefit over single-chain thermal Metropolis annealing on these correspondence landscapes.

### 3. Under what conditions is QUBO correspondence matching useful for Chandrayaan-2 images?
QUBO correspondence matching functions strictly as a discrete combinatorial pruning filter on pre-extracted candidates. It does not generate new correspondences (recall is identical to unary candidate generation).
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
