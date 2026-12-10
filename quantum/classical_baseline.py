"""
quantum/classical_baseline.py
==============================
Classical Hungarian Algorithm baseline for QUBO correspondence problems.

Provides the provably-optimal assignment under a linear cost model for
direct benchmarking against Quantum Annealing and QAOA solutions.

Uses the Jonker-Volgenant or a NumPy-native Hungarian implementation
(no scipy.optimize.linear_sum_assignment dependency required, though
that is used as a fast C-backed fallback when available).

References
----------
- Kuhn (1955), "The Hungarian Method for the Assignment Problem",
  Naval Research Logistics Quarterly.
- quantum/QUANTUM_COMPUTING_RESEARCH.txt §3 (classical pipeline)
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

import numpy as np

log = logging.getLogger(__name__)


class HungarianSolver:
    """
    Solves the linear assignment problem using the Hungarian algorithm.

    Given a cost matrix C (N_s × N_r), finds the minimum-cost matching.
    For the QUBO correspondence problem, C = -U (negative unary affinity)
    so that maximum affinity = minimum cost.

    Parameters
    ----------
    confidence_threshold : float
        Minimum unary affinity for a match to be accepted post-assignment.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.20,
        restrict_below_threshold: bool = False,
        restrict_to_candidates: bool = False,
    ) -> None:
        self.conf_thresh = float(confidence_threshold)
        self.restrict_below_threshold = bool(restrict_below_threshold)
        self.restrict_to_candidates = bool(restrict_to_candidates)

    def solve(
        self,
        unary: np.ndarray,
        pairs: np.ndarray,
        src_xy: np.ndarray,
        ref_xy: np.ndarray,
        Q: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Find optimal correspondence using Hungarian assignment.

        Parameters
        ----------
        unary  : (N_s, N_r) float64 — unary affinity matrix
        pairs  : (M, 2) int — candidate (i,j) pairs from QUBOBuilder
        src_xy : (N_s, 2) float32 — source keypoints (col, row)
        ref_xy : (N_r, 2) float32 — reference keypoints (col, row)
        Q      : (M, M) float64 — optional QUBO matrix for fair energy evaluation

        Returns
        -------
        dict with:
            'solution'          : (M,) int binary vector (1 = match accepted)
            'src_xy'            : (K, 2) accepted source coords
            'ref_xy'            : (K, 2) accepted reference coords
            'confidence'        : (K,) affinity scores of accepted matches
            'energy'            : float — full QUBO energy x^T Q x (if Q provided) or negative affinity
            'linear_cost_energy': float — negative total affinity
            'runtime_s'         : float
            'solver'            : 'hungarian_candidates' or 'hungarian_dense'
        """
        t0 = time.time()
        N_s, N_r = unary.shape

        if N_s == 0 or N_r == 0:
            return self._empty_result(len(pairs), t0)

        # Cost matrix = negative unary (minimising cost = maximising affinity)
        cost = -unary.copy()
        cand_mask = np.zeros((N_s, N_r), dtype=bool)
        if len(pairs) > 0:
            cand_mask[pairs[:, 0], pairs[:, 1]] = True

        if self.restrict_to_candidates:
            cost[~cand_mask] = 1e9

        if self.restrict_below_threshold:
            cost[unary < self.conf_thresh] = 1e9

        # Run Hungarian algorithm
        row_ind, col_ind = self._hungarian(cost)

        # Accept only matches above threshold
        matched_src_xy = []
        matched_ref_xy = []
        matched_conf = []
        accepted_pairs = set()

        for r, c in zip(row_ind, col_ind):
            if self.restrict_to_candidates and not cand_mask[r, c]:
                continue
            aff = unary[r, c]
            if aff >= self.conf_thresh:
                matched_src_xy.append(src_xy[r])
                matched_ref_xy.append(ref_xy[c])
                matched_conf.append(float(aff))
                accepted_pairs.add((int(r), int(c)))

        # Build binary solution vector aligned to the QUBO pairs list
        solution = np.zeros(len(pairs), dtype=np.int32)
        for k, (i, j) in enumerate(pairs):
            if (int(i), int(j)) in accepted_pairs:
                solution[k] = 1

        linear_energy = -float(sum(matched_conf))  # Linear assignment cost
        if Q is not None and len(solution) > 0:
            qubo_energy = float(solution @ Q @ solution)
        else:
            qubo_energy = linear_energy

        runtime = time.time() - t0
        solver_name = "hungarian_candidates" if self.restrict_to_candidates else "hungarian_dense"
        log.debug(
            "Hungarian (%s): %d/%d matches accepted, linear_cost=%.4f, qubo_energy=%.4f, t=%.3fs",
            solver_name, len(matched_conf), len(row_ind), linear_energy, qubo_energy, runtime,
        )

        out_src = np.array(matched_src_xy, dtype=np.float32) if matched_src_xy else np.empty((0, 2), dtype=np.float32)
        out_ref = np.array(matched_ref_xy, dtype=np.float32) if matched_ref_xy else np.empty((0, 2), dtype=np.float32)
        out_conf = np.array(matched_conf, dtype=np.float32)

        return {
            "solution": solution,
            "src_xy": out_src,
            "ref_xy": out_ref,
            "confidence": out_conf,
            "energy": qubo_energy,
            "linear_cost_energy": linear_energy,
            "runtime_s": runtime,
            "solver": solver_name,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Hungarian implementation
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _hungarian(cost: np.ndarray):
        """
        Solve the linear assignment problem.
        Falls back to scipy if available (faster C backend), otherwise
        uses a pure-NumPy O(n³) implementation.
        """
        try:
            from scipy.optimize import linear_sum_assignment
            return linear_sum_assignment(cost)
        except ImportError:
            return HungarianSolver._hungarian_numpy(cost)

    @staticmethod
    def _hungarian_numpy(cost: np.ndarray):
        """
        Pure-NumPy Hungarian algorithm (O(n³)).
        Handles rectangular matrices (N_s × N_r, N_s ≤ N_r).
        """
        C = np.array(cost, dtype=np.float64)
        n, m = C.shape

        # Pad to square if needed
        if n > m:
            C = np.hstack([C, np.full((n, n - m), C.max() + 1e9)])
            m = n
        elif m > n:
            C = np.vstack([C, np.full((m - n, m), C.max() + 1e9)])
            n = m

        N = n
        # Step 1: subtract row minimums
        C -= C.min(axis=1, keepdims=True)
        # Step 2: subtract col minimums
        C -= C.min(axis=0, keepdims=True)

        # Step 3–7: cover zeros and augment
        assignment = np.full(N, -1, dtype=np.int32)
        for _ in range(N * 2):
            # Find zero positions
            zero_rows, zero_cols = np.where(C == 0)
            if len(zero_rows) == 0:
                break
            # Greedy assignment of uncovered zeros
            assigned_rows, assigned_cols = set(), set()
            for r, c in zip(zero_rows, zero_cols):
                if r not in assigned_rows and c not in assigned_cols:
                    assignment[r] = c
                    assigned_rows.add(r)
                    assigned_cols.add(c)

            if len(assigned_rows) == N:
                break

            # Cover rows/cols without assignments and with zeros
            covered_rows = set(assigned_rows)
            covered_cols = set()
            for r, c in zip(zero_rows, zero_cols):
                if r not in covered_rows:
                    covered_cols.add(c)
            for r, c in zip(zero_rows, zero_cols):
                if c in covered_cols and r not in covered_rows:
                    covered_rows.add(r)

            uncovered_mask = np.ones((N, N), dtype=bool)
            for r in covered_rows:
                uncovered_mask[r, :] = False
            for c in covered_cols:
                uncovered_mask[:, c] = False

            uncovered_vals = C[uncovered_mask]
            if len(uncovered_vals) == 0:
                break
            min_val = uncovered_vals.min()
            if min_val <= 0:
                break

            C[uncovered_mask] -= min_val
            for r in covered_rows:
                for c_ in covered_cols:
                    C[r, c_] += min_val

        # Extract result for original (pre-pad) dimensions
        orig_n, orig_m = cost.shape
        row_ind = np.where(assignment >= 0)[0]
        col_ind = assignment[row_ind]

        # Filter to original dimensions
        mask = (row_ind < orig_n) & (col_ind < orig_m)
        return row_ind[mask], col_ind[mask]

    def _empty_result(self, M: int, t0: float) -> Dict[str, Any]:
        solver_name = "hungarian_candidates" if self.restrict_to_candidates else "hungarian_dense"
        return {
            "solution": np.zeros(M, dtype=np.int32),
            "src_xy": np.empty((0, 2), dtype=np.float32),
            "ref_xy": np.empty((0, 2), dtype=np.float32),
            "confidence": np.empty(0, dtype=np.float32),
            "energy": 0.0,
            "runtime_s": time.time() - t0,
            "solver": solver_name,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Classical QUBO Solver: Simulated Annealing
# ─────────────────────────────────────────────────────────────────────────────

class ClassicalSimulatedAnnealer:
    """
    Classical Simulated Annealing baseline for QUBO problems.

    Minimises H(x) = x^T Q x over x ∈ {0,1}^M using single-bit flip Metropolis updates.
    Provides a fair classical benchmark against Simulated Quantum Annealing (SQA) on
    the exact same objective function.
    """

    def __init__(
        self,
        n_sweeps: int = 1000,
        n_reads: int = 5,
        T_start: float = 5.0,
        T_end: float = 0.01,
        seed: int = 42,
    ) -> None:
        self.n_sweeps = int(n_sweeps)
        self.n_reads = int(n_reads)
        self.T_start = float(T_start)
        self.T_end = float(T_end)
        self.seed = int(seed)

    def solve(self, Q: np.ndarray) -> Dict[str, Any]:
        t0 = time.time()
        Q = np.asarray(Q, dtype=np.float64)
        M = Q.shape[0]

        if M == 0:
            return {
                "solution": np.zeros(0, dtype=np.int32),
                "energy": 0.0,
                "all_energies": [],
                "runtime_s": time.time() - t0,
                "n_vars": 0,
                "solver": "simulated_annealing_classical",
            }

        Q_sym = (Q + Q.T) / 2.0
        h = np.diag(Q_sym).copy()
        rng = np.random.default_rng(self.seed)

        best_x: Optional[np.ndarray] = None
        best_e = np.inf
        all_energies = []
        T_schedule = np.geomspace(self.T_start, self.T_end, self.n_sweeps)

        for read in range(self.n_reads):
            x = rng.integers(0, 2, size=M, dtype=np.int32)
            cur_e = float(x @ Q_sym @ x)
            read_best_x = x.copy()
            read_best_e = cur_e

            for T in T_schedule:
                for i in rng.permutation(M):
                    delta = 1 - 2 * x[i]
                    dE = (h[i] + 2.0 * (Q_sym[i] @ x - h[i] * x[i])) * delta
                    if dE <= 0.0 or rng.random() < np.exp(-dE / T):
                        x[i] = 1 - x[i]
                        cur_e += dE
                        if cur_e < read_best_e:
                            read_best_e = cur_e
                            read_best_x = x.copy()

            all_energies.append(float(read_best_e))
            if read_best_e < best_e:
                best_e = read_best_e
                best_x = read_best_x.copy()

        runtime = time.time() - t0
        return {
            "solution": best_x.astype(np.int32) if best_x is not None else np.zeros(M, dtype=np.int32),
            "energy": float(best_e),
            "all_energies": all_energies,
            "runtime_s": runtime,
            "n_vars": M,
            "solver": "simulated_annealing_classical",
        }


# ─────────────────────────────────────────────────────────────────────────────
# Graph Matching Baseline: Leordeanu-Hebert Spectral Technique
# ─────────────────────────────────────────────────────────────────────────────

class SpectralMatchingSolver:
    """
    Leordeanu & Hebert (2005) Spectral Graph Matching baseline.
    Finds correspondences by computing the principal eigenvector of the
    candidate affinity matrix and discretizing with greedy one-to-one mapping.
    """

    def __init__(self, n_iter: int = 50, tol: float = 1e-5, conf_thresh: float = 0.20) -> None:
        self.n_iter = int(n_iter)
        self.tol = float(tol)
        self.conf_thresh = float(conf_thresh)

    def solve(
        self,
        unary: np.ndarray,
        pairs: np.ndarray,
        src_xy: np.ndarray,
        ref_xy: np.ndarray,
        src_scales: Optional[np.ndarray] = None,
        ref_scales: Optional[np.ndarray] = None,
        src_angles: Optional[np.ndarray] = None,
        ref_angles: Optional[np.ndarray] = None,
        gsd_ratio: float = 1.0,
    ) -> Dict[str, Any]:
        t0 = time.time()
        M = len(pairs)
        if M == 0:
            return {
                "solution": np.zeros(0, dtype=np.int32),
                "src_xy": np.empty((0, 2), dtype=np.float32),
                "ref_xy": np.empty((0, 2), dtype=np.float32),
                "confidence": np.empty(0, dtype=np.float32),
                "energy": 0.0,
                "runtime_s": time.time() - t0,
                "solver": "spectral_matching",
            }

        # Build affinity matrix A (M x M)
        A = np.zeros((M, M), dtype=np.float64)
        for k in range(M):
            i, j = pairs[k]
            A[k, k] = max(0.0, float(unary[i, j]))

        eps = 0.25
        for k in range(M):
            i, j = pairs[k]
            for l in range(k + 1, M):
                p, q = pairs[l]
                if i == p or j == q:
                    continue  # Conflicting candidate pairs have zero compatibility

                d_src = np.linalg.norm(src_xy[i] - src_xy[p]) + 1e-9
                d_ref = np.linalg.norm(ref_xy[j] - ref_xy[q]) + 1e-9

                if (
                    src_scales is not None and ref_scales is not None
                    and i < len(src_scales) and p < len(src_scales)
                    and j < len(ref_scales) and q < len(ref_scales)
                ):
                    s_est = 0.5 * (
                        float(ref_scales[j]) / (float(src_scales[i]) + 1e-9)
                        + float(ref_scales[q]) / (float(src_scales[p]) + 1e-9)
                    )
                elif gsd_ratio > 0:
                    s_est = 1.0 / gsd_ratio
                else:
                    s_est = 1.0

                ratio_err = abs(d_ref / (d_src * s_est + 1e-9) - 1.0)
                geo_score = np.exp(-(ratio_err / eps) ** 2)
                A[k, l] = geo_score
                A[l, k] = geo_score

        # Power iteration to compute principal eigenvector
        v = np.ones(M, dtype=np.float64) / np.sqrt(M)
        for _ in range(self.n_iter):
            v_next = A @ v
            norm = np.linalg.norm(v_next)
            if norm < 1e-12:
                break
            v_next = v_next / norm
            if np.linalg.norm(v_next - v) < self.tol:
                v = v_next
                break
            v = v_next

        # Greedy discretization respecting one-to-one constraints
        solution = np.zeros(M, dtype=np.int32)
        remaining = set(range(M))
        matched_src, matched_ref, matched_conf = [], [], []

        while remaining:
            best_k = max(remaining, key=lambda k: v[k])
            if v[best_k] <= 0:
                break
            remaining.remove(best_k)
            i_best, j_best = pairs[best_k]
            aff = float(unary[i_best, j_best])
            if aff >= self.conf_thresh:
                solution[best_k] = 1
                matched_src.append(src_xy[i_best])
                matched_ref.append(ref_xy[j_best])
                matched_conf.append(aff)

            # Prune conflicting candidates
            to_remove = [k for k in remaining if pairs[k][0] == i_best or pairs[k][1] == j_best]
            for k in to_remove:
                remaining.remove(k)

        runtime = time.time() - t0
        return {
            "solution": solution,
            "src_xy": np.array(matched_src, dtype=np.float32) if matched_src else np.empty((0, 2), dtype=np.float32),
            "ref_xy": np.array(matched_ref, dtype=np.float32) if matched_ref else np.empty((0, 2), dtype=np.float32),
            "confidence": np.array(matched_conf, dtype=np.float32),
            "energy": -float(sum(matched_conf)),
            "runtime_s": runtime,
            "solver": "spectral_matching",
        }


# ─────────────────────────────────────────────────────────────────────────────
# Plain Feature Baseline: SIFT + Lowe (0.75) + RANSAC Homography
# ─────────────────────────────────────────────────────────────────────────────

def sift_ransac_baseline(
    src: np.ndarray,
    ref: np.ndarray,
    ratio_thresh: float = 0.75,
    ransac_thresh: float = 3.0,
    n_features: int = 0,
) -> Dict[str, Any]:
    """
    Standard classical baseline: SIFT feature detection & description,
    Lowe ratio test filtering, and RANSAC homography estimation.
    """
    t0 = time.time()
    try:
        import cv2
    except ImportError:
        return {
            "src_xy": np.empty((0, 2), dtype=np.float32),
            "ref_xy": np.empty((0, 2), dtype=np.float32),
            "runtime_s": time.time() - t0,
            "solver": "sift_ransac",
            "n_matches": 0,
        }

    src_gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY) if src.ndim == 3 else src
    ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY) if ref.ndim == 3 else ref

    sift = cv2.SIFT_create(nfeatures=n_features) if n_features > 0 else cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(src_gray, None)
    kp2, des2 = sift.detectAndCompute(ref_gray, None)

    if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
        return {
            "src_xy": np.empty((0, 2), dtype=np.float32),
            "ref_xy": np.empty((0, 2), dtype=np.float32),
            "runtime_s": time.time() - t0,
            "solver": "sift_ransac",
            "n_matches": 0,
        }

    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(des1, des2, k=2)

    good = []
    for m_tuple in matches:
        if len(m_tuple) >= 1:
            m = m_tuple[0]
            if ratio_thresh is None or ratio_thresh >= 1.0:
                good.append(m)
            elif len(m_tuple) >= 2 and m.distance < ratio_thresh * m_tuple[1].distance:
                good.append(m)

    if len(good) < 4:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]) if good else np.empty((0, 2), dtype=np.float32)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]) if good else np.empty((0, 2), dtype=np.float32)
        return {
            "src_xy": src_pts,
            "ref_xy": dst_pts,
            "runtime_s": time.time() - t0,
            "solver": "sift_ransac",
            "n_matches": len(good),
        }

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good])
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good])

    H_est, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransac_thresh)
    if inlier_mask is not None:
        mask = inlier_mask.ravel() == 1
        src_pts = src_pts[mask]
        dst_pts = dst_pts[mask]

    runtime = time.time() - t0
    return {
        "src_xy": src_pts,
        "ref_xy": dst_pts,
        "runtime_s": runtime,
        "solver": "sift_ransac",
        "n_matches": len(src_pts),
    }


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
    row_ind, col_ind = HungarianSolver._hungarian(C)

    selected_pairs = set()
    for r, c in zip(row_ind, col_ind):
        if r < N_s and c < N_r and profit[r, c] > 0:
            selected_pairs.add((int(r), int(c)))

    sol = np.zeros(len(pairs), dtype=np.int32)
    for k, (i, j) in enumerate(pairs):
        if (int(i), int(j)) in selected_pairs and (float(affinities[k]) - tau) > 0:
            sol[k] = 1
    return sol


class MaxWeightMatchingSolver:
    """
    Solves Maximum-Weight Bipartite Matching on the candidate graph with profit w_k = a_k - tau.
    """

    def __init__(self, tau: float = 0.70) -> None:
        self.tau = float(tau)

    def solve(
        self,
        unary: np.ndarray,
        pairs: np.ndarray,
        src_xy: np.ndarray,
        ref_xy: np.ndarray,
        Q: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        t0 = time.time()
        N_s, N_r = unary.shape
        M = len(pairs)
        if M == 0:
            return {
                "solution": np.zeros(0, dtype=np.int32),
                "src_xy": np.empty((0, 2), dtype=np.float32),
                "ref_xy": np.empty((0, 2), dtype=np.float32),
                "confidence": np.empty((0,), dtype=np.float32),
                "energy": 0.0,
                "linear_cost_energy": 0.0,
                "runtime_s": time.time() - t0,
                "solver": "maxweight_matching",
            }

        affinities = np.array([unary[i, j] for i, j in pairs], dtype=np.float64)
        solution = solve_maxweight_matching(pairs, affinities, self.tau, N_s, N_r)

        sel = np.where(solution == 1)[0]
        matched_src_xy = src_xy[pairs[sel, 0]] if len(sel) > 0 else np.empty((0, 2), dtype=np.float32)
        matched_ref_xy = ref_xy[pairs[sel, 1]] if len(sel) > 0 else np.empty((0, 2), dtype=np.float32)
        matched_conf = affinities[sel] if len(sel) > 0 else np.empty((0,), dtype=np.float32)

        linear_energy = -float(np.sum(matched_conf)) if len(matched_conf) > 0 else 0.0
        qubo_energy = float(solution @ Q @ solution) if (Q is not None and len(solution) > 0) else linear_energy
        runtime = time.time() - t0

        return {
            "solution": solution,
            "src_xy": matched_src_xy,
            "ref_xy": matched_ref_xy,
            "confidence": matched_conf,
            "energy": qubo_energy,
            "linear_cost_energy": linear_energy,
            "runtime_s": runtime,
            "solver": "maxweight_matching",
        }
