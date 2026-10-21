# Simulated / Quantum-Inspired QUBO Correspondence Module

## Overview

This directory contains research implementations of **simulated and quantum-inspired correspondence solvers** for keypoint matching on lunar imagery (SIH 2026 PS-26166 context):

- **Simulated Quantum Annealing (SQA):** Path-Integral Monte Carlo (PIMC) simulation running on standard CPU.
- **QAOA Statevector Simulation:** Classical NumPy simulation of the Quantum Approximate Optimization Algorithm for gate-based quantum circuits ($M \le 18$ variables).
- **Classical Baselines:** Classical Simulated Annealing (SA) on QUBO, Hungarian bipartite matching algorithm, and standard SIFT + Lowe ratio test (0.75) + RANSAC homography.

> [!NOTE]
> All algorithms in this module run entirely on classical CPU using NumPy / OpenCV. No quantum hardware or cloud QPU access is utilized. Benchmark measurements show that quantum-inspired heuristics (SQA) do **not** provide speedup or accuracy improvements over classical baselines on this problem.

---

## Directory Structure

```
quantum/
├── __init__.py               # Package exports
├── qubo_builder.py           # QUBO / Ising Hamiltonian constructor
├── annealer.py               # Simulated Quantum Annealing (PIMC, CPU-only)
├── qaoa.py                   # QAOA statevector simulator (NumPy, M <= 18, CPU-only)
├── classical_baseline.py     # Hungarian, Classical SA, and SIFT+RANSAC baselines
├── matcher_qubo.py           # M4 — BaseMatcher-compliant QUBO matcher
├── benchmark.py              # Empirical evaluation against ground-truth homography
├── test_quantum_matcher.py   # Automated test suite (21 unit tests)
└── results/                  # Benchmark output JSON reports
    └── benchmark.json        (auto-generated benchmark results)
```

---

## Problem Formulation

The keypoint correspondence problem is formulated as a Quadratic Unconstrained Binary Optimization (QUBO) problem:

### Binary Variables

$$x_{i,j} = 1 \text{ if source keypoint } p_i \text{ matches reference keypoint } q_j$$

### QUBO Hamiltonian

$$\min_{x \in \{0,1\}^M} H(x) = - \sum_{i,j} U(p_i, q_j) x_{i,j} - \sum_{\substack{(i,j),(k,l) \\ i \neq k, j \neq l}} W_{ijkl} x_{i,j} x_{k,l} + \lambda \sum_i \left(\sum_j x_{i,j} - 1\right)^2 + \lambda \sum_j \left(\sum_i x_{i,j} - 1\right)^2$$

| Term | Description |
|------|-------------|
| $U(p_i, q_j)$ | Descriptor cosine similarity + scale/angle compatibility |
| $W_{ijkl}$ | Distance-ratio and angular geometric consistency |
| $\lambda$ | Lagrange penalty for one-to-one constraint enforcement |

---

## Solvers

### 1. Simulated Quantum Annealing (`solver='sqa'`)
Path-Integral Monte Carlo (PIMC) simulation on CPU:
- $P=16$ Trotter slices (classical replicas)
- Transverse field schedule: $\Gamma(t): 3.0 \to 0.001$
- Temperature schedule: $T(t): 5.0 \to 0.01$ (geometric)
- Evaluates quantum tunnelling heuristics on CPU.

### 2. QAOA Statevector Simulation (`solver='qaoa'`)
Gate-level statevector simulation in NumPy:
- $p=2$ layers of alternating problem $U_P(\gamma)$ and mixer $U_M(\beta)$ unitaries
- Vectorized state manipulations over $2^M$ computational basis states
- Problem matrix normalized by $\|Q\|_\infty$ for Nelder-Mead stability
- Limited to $M \le 18$ variables due to exponential $2^M$ statevector memory scaling; automatically falls back to SQA with identical parameters for $M > 18$.

### 3. Classical Simulated Annealing (`solver='classical_sa'`)
Single-spin Metropolis simulated annealing on the exact same QUBO matrix $Q$:
- Direct classical optimization baseline using the identical thermal schedule and read count.

### 4. Classical Hungarian Algorithm (`solver='classical'`)
Solves the linear assignment problem on negative unary costs $-U$:
- Provably guarantees strict one-to-one matching (0.0% constraint violations).
- Evaluated on both linear assignment cost and full QUBO objective $x^T Q x$.

### 5. Classical Feature Baseline (`sift_ransac`)
Standard computer vision pipeline: SIFT detection & description + Lowe ratio test ($0.75$) + RANSAC homography estimation ($3.0$ px threshold).

---

## Empirical Benchmark Results

### 1. Multi-Seed Benchmark (5 Seeds: 42, 43, 44, 45, 46)
Tested on synthetic lunar image pairs ($128 \times 128$ px, rotation $8.0^\circ$, scale $1.15$, $N_{kp}=30$, $M=150$ QUBO variables) evaluated directly against ground-truth homography $H_{true}$:

| Solver | Matches | Inliers | Precision (%) | Median Err (px) | QUBO Energy $x^T Q x$ | Constraint Violations (%) | Runtime (s) |
|---|---|---|---|---|---|---|---|
| **`sift_ransac`** | **20.2 ± 6.7** | **20.2 ± 6.7** | **100.0% ± 0.0%** | **0.19 ± 0.05** | N/A | **0.0% ± 0.0%** | **0.01s ± 0.00s** |
| `classical` (Hungarian) | 20.8 ± 2.8 | 13.0 ± 3.4 | 61.7% ± 9.6% | 1.05 ± 1.17 | -428.8 ± 97.5 | **0.0% ± 0.0%** | 0.20s ± 0.06s |
| `classical_sa` | 27.4 ± 2.2 | 14.8 ± 2.1 | 54.1% ± 6.6% | 1.21 ± 1.45 | -564.3 ± 90.5 | 23.6% ± 4.8% | 1.32s ± 0.01s |
| `sqa` (PIMC CPU) | 27.2 ± 2.5 | 14.4 ± 2.6 | 52.8% ± 7.1% | 2.25 ± 2.30 | -564.8 ± 90.9 | 23.6% ± 4.5% | 26.85s ± 0.20s |
| `qaoa` (fallback to SQA) | 27.2 ± 2.5 | 14.4 ± 2.6 | 52.8% ± 7.1% | 2.25 ± 2.30 | -564.8 ± 90.9 | 23.6% ± 4.5% | 26.79s ± 0.11s |

### 2. Real QAOA Statevector Performance ($M \le 16$)
Evaluating the vectorized QAOA simulator ($p=2$, $Q$ normalized, Nelder-Mead restarts=3):

| Qubits ($M$) | Runtime (s) | Expected Energy $\langle H_P \rangle$ | Ground State Energy $E_{min}$ | Approximation Ratio | Ground State Probability $P(GS)$ |
|---|---|---|---|---|---|
| 6 | 0.103s | -20.86 | -67.95 | 0.3070 | 0.1844 |
| 8 | 0.152s | -140.39 | -231.44 | 0.6066 | 0.0747 |
| 10 | 0.294s | 0.59 | -178.90 | -0.0033 | 0.0006 |
| 12 | 0.706s | -165.61 | -316.60 | 0.5231 | 0.0681 |
| 14 | 2.524s | -127.24 | -245.33 | 0.5187 | 0.0362 |
| 16 | 9.555s | -105.41 | -582.24 | 0.1810 | 0.00003 |

---

## Critical Findings and Limitations

1. **No Quantum Speedup or Quality Advantage:**
   - Classical Simulated Annealing running on CPU achieves identical QUBO energy ($-564.3$ vs $-564.8$) and identical precision ($54.1\%$ vs $52.8\%$) to Simulated Quantum Annealing, but runs **20x faster** ($1.32$s vs $26.85$s).
2. **Standard Classical CV Significantly Outperforms QUBO:**
   - Standard SIFT + Lowe ratio test ($0.75$) + RANSAC achieves **100% precision** with $0.19$ px median error in **$0.01$s**, completely dominating all QUBO solvers in precision, runtime, and reliability.
3. **Constraint Violations in QUBO Solvers:**
   - Due to the soft quadratic penalty $\lambda (\sum x - 1)^2$, QUBO solvers (SQA and Classical SA) achieve lower mathematical energy ($-564$) than Hungarian ($-428$) by activating conflicting candidate pairs, resulting in **$23.6\%$ duplicate match violations** and lower precision.
4. **Hungarian Linear Cost vs. Full QUBO Energy:**
   - Comparing Hungarian's linear cost ($-23.9$) against SQA's quadratic energy ($-663.4$) was an invalid comparison. Evaluated on the full QUBO objective $x^T Q x$, the Hungarian solution achieves an energy of $-550.5$ (or $-428.8$ average) with $0.0\%$ constraint violations.
5. **QAOA Scaling Limits:**
   - Gate-level QAOA simulation requires $2^M$ complex amplitudes, restricting feasible simulation to $M \le 18$. For practical correspondence matching ($M = 150$), QAOA automatically falls back to classical SQA simulation.

---

## Running the Benchmark & Tests

```bash
# Run correspondence benchmark across all solvers
python -m quantum.benchmark --size 128 --n-kp 30 --solver all --seed 42

# Run unit tests
python -m unittest quantum.test_quantum_matcher -v
```
