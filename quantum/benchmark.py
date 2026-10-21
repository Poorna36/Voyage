"""
quantum/benchmark.py
====================
Quantum vs. Classical Benchmarking Harness.

Runs all three solvers (SQA, QAOA, Hungarian) on the same QUBO problem
and produces a comparative report:
  - Solution quality (QUBO energy, constraint satisfaction)
  - Correspondence accuracy (synthetic ground truth RMSE)
  - Runtime breakdown

Synthetic test generation:
  Creates a controlled lunar-like image pair with known ground truth
  correspondences (via homography), then benchmarks all solvers.

Usage
-----
  python -m quantum.benchmark [--n-kp 50] [--solver all|sqa|qaoa|classical]

References
----------
- quantum/QUANTUM_COMPUTING_RESEARCH.txt §5 (hardware constraints)
- docs/VALIDATION.md (evaluation protocol)
- src/evaluation/metrics.py
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic test data generator
# ─────────────────────────────────────────────────────────────────────────────

def _make_synthetic_pair(
    size: int = 256,
    n_true_matches: int = 30,
    rotation_deg: float = 8.0,
    scale: float = 1.15,
    tx: float = 12.0,
    ty: float = -8.0,
    noise_sigma: float = 1.5,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Generate a synthetic image pair with known ground-truth correspondences.

    Creates a lunar-textured source image (noise + crater-like blobs),
    applies a similarity transform to get the reference image, and records
    the true (src_xy, ref_xy) correspondence pairs.

    Returns
    -------
    dict with:
        'src'       : (H, W) uint8 source image
        'ref'       : (H, W) uint8 reference image
        'H_true'    : (3, 3) true homography matrix
        'gt_src_xy' : (K, 2) float32 ground truth source coords
        'gt_ref_xy' : (K, 2) float32 ground truth reference coords
    """
    rng = np.random.default_rng(seed)

    # ── Lunar-like texture ────────────────────────────────────────────────────
    # Base: smooth noise simulating regolith
    base = rng.standard_normal((size, size)).astype(np.float32)
    # Smooth to simulate surface texture
    try:
        from scipy.ndimage import gaussian_filter
        base = gaussian_filter(base, sigma=3.0)
    except ImportError:
        # Manual 5x5 box blur if scipy unavailable
        kernel = np.ones((5, 5), dtype=np.float32) / 25.0
        base = _convolve2d_simple(base, kernel)

    # Add crater-like dark circles
    for _ in range(rng.integers(5, 20)):
        cx = rng.integers(10, size - 10)
        cy = rng.integers(10, size - 10)
        r = rng.integers(4, 25)
        Y, X = np.ogrid[:size, :size]
        mask = (X - cx) ** 2 + (Y - cy) ** 2 <= r ** 2
        base[mask] -= rng.uniform(0.5, 1.5)

    # Normalise to uint8
    lo, hi = base.min(), base.max()
    src_img = np.clip((base - lo) / (hi - lo + 1e-9) * 255, 0, 255).astype(np.uint8)

    # ── Build homography ──────────────────────────────────────────────────────
    cx, cy = size / 2.0, size / 2.0
    theta = np.radians(rotation_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    # Similarity: translate to centre, rotate+scale, translate back, then shift
    H_true = np.array([
        [scale * cos_t, -scale * sin_t, cx + tx - scale * (cos_t * cx - sin_t * cy)],
        [scale * sin_t,  scale * cos_t, cy + ty - scale * (sin_t * cx + cos_t * cy)],
        [0.0,            0.0,           1.0],
    ], dtype=np.float64)

    # ── Warp source to create reference ───────────────────────────────────────
    ref_img = _warp_image(src_img, H_true, (size, size))

    # ── Ground truth keypoint pairs ───────────────────────────────────────────
    # Place keypoints on a grid inside valid region
    margin = 20
    xs = rng.uniform(margin, size - margin, n_true_matches).astype(np.float32)
    ys = rng.uniform(margin, size - margin, n_true_matches).astype(np.float32)
    gt_src_xy = np.column_stack([xs, ys])

    # Apply homography to get reference coords
    ones = np.ones((n_true_matches, 1), dtype=np.float64)
    src_h = np.hstack([gt_src_xy.astype(np.float64), ones])
    ref_h = (H_true @ src_h.T).T
    gt_ref_xy = (ref_h[:, :2] / ref_h[:, 2:3]).astype(np.float32)

    # Filter pairs where reference coords are inside the image
    in_bounds = (
        (gt_ref_xy[:, 0] >= 0) & (gt_ref_xy[:, 0] < size) &
        (gt_ref_xy[:, 1] >= 0) & (gt_ref_xy[:, 1] < size)
    )
    gt_src_xy = gt_src_xy[in_bounds]
    gt_ref_xy = gt_ref_xy[in_bounds]

    return {
        "src": src_img,
        "ref": ref_img,
        "H_true": H_true,
        "gt_src_xy": gt_src_xy,
        "gt_ref_xy": gt_ref_xy,
    }


def _warp_image(
    img: np.ndarray, H: np.ndarray, out_shape: Tuple[int, int]
) -> np.ndarray:
    """Apply homography H to image. Falls back to nearest-neighbour if cv2 unavailable."""
    try:
        import cv2
        H_inv = np.linalg.inv(H)
        return cv2.warpPerspective(
            img, H, (out_shape[1], out_shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
    except ImportError:
        # Manual bilinear warp
        H_inv = np.linalg.inv(H)
        H, W = out_shape
        out = np.zeros((H, W), dtype=img.dtype)
        for row in range(H):
            for col in range(W):
                src_h = H_inv @ np.array([col, row, 1.0])
                sx, sy = src_h[0] / src_h[2], src_h[1] / src_h[2]
                ix, iy = int(sx), int(sy)
                if 0 <= ix < img.shape[1] and 0 <= iy < img.shape[0]:
                    out[row, col] = img[iy, ix]
        return out


def _convolve2d_simple(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Simple 2D convolution via sliding window (no scipy/cv2)."""
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode="reflect")
    out = np.zeros_like(img)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            out[i, j] = np.sum(padded[i:i+kh, j:j+kw] * kernel)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation metrics
# ─────────────────────────────────────────────────────────────────────────────

def _rmse(
    pred_src: np.ndarray, pred_ref: np.ndarray, gt_src: np.ndarray, gt_ref: np.ndarray
) -> Tuple[float, int, int]:
    """
    Compute RMSE between predicted and GT correspondences using nearest-GT assignment.
    Only evaluates on GT points that have a predicted match within 5px gating radius.

    Returns (rmse, n_gated_gt_points, n_total_gt_points).
    """
    if len(pred_src) == 0 or len(gt_src) == 0:
        return float("inf"), 0, len(gt_src)

    r_max = 5.0  # gating radius in pixels
    errors = []

    for g_src, g_ref in zip(gt_src, gt_ref):
        # Find nearest predicted match to this GT source point
        dists_src = np.linalg.norm(pred_src - g_src, axis=1)
        nearest_k = np.argmin(dists_src)
        if dists_src[nearest_k] > r_max:
            continue
        # Error = distance in reference space
        err = np.linalg.norm(pred_ref[nearest_k] - g_ref)
        errors.append(err)

    if not errors:
        return float("inf"), 0, len(gt_src)
    return float(np.sqrt(np.mean(np.array(errors) ** 2))), len(errors), len(gt_src)


def eval_matches(
    src_xy: np.ndarray, ref_xy: np.ndarray, H_true: np.ndarray, thr: float = 3.0
) -> Dict[str, Any]:
    """
    Evaluate predicted correspondences directly against true homography H_true.
    Does not depend on nearest-neighbour gating to synthetic keypoints.
    """
    if len(src_xy) == 0:
        return dict(n=0, inliers=0, precision=0.0, median_err=float("inf"))
    p = np.hstack([src_xy, np.ones((len(src_xy), 1))]) @ H_true.T
    err = np.linalg.norm(p[:, :2] / p[:, 2:3] - ref_xy, axis=1)
    inl = err < thr
    return dict(
        n=int(len(err)),
        inliers=int(inl.sum()),
        precision=float(inl.mean()),
        median_err=float(np.median(err)) if len(err) > 0 else float("inf"),
    )


def _constraint_violation(solution: np.ndarray, pairs: np.ndarray) -> float:
    """
    Compute one-to-one constraint violation rate.
    Returns fraction of source/reference keypoints matched more than once.
    """
    if solution is None or len(solution) == 0 or pairs is None or len(pairs) == 0:
        return 0.0
    selected = pairs[solution == 1]
    if len(selected) == 0:
        return 0.0

    n_dup_src = len(selected) - len(np.unique(selected[:, 0]))
    n_dup_ref = len(selected) - len(np.unique(selected[:, 1]))
    total = len(selected)
    return float((n_dup_src + n_dup_ref) / (2 * total + 1e-9))


# ─────────────────────────────────────────────────────────────────────────────
# Main benchmark runner
# ─────────────────────────────────────────────────────────────────────────────

class QuantumBenchmark:
    """
    Runs and compares quantum and classical solvers on a QUBO correspondence problem.

    Usage
    -----
    bench = QuantumBenchmark()
    report = bench.run(n_kp=50, solvers=['sqa', 'qaoa', 'classical'])
    bench.print_report(report)
    bench.save_report(report, 'quantum/results/benchmark.json')
    """

    def __init__(
        self,
        image_size: int = 256,
        n_true_matches: int = 25,
        seed: int = 42,
    ) -> None:
        self.image_size = image_size
        self.n_true_matches = n_true_matches
        self.seed = seed

    def run(
        self,
        n_kp: int = 60,
        solvers: Optional[List[str]] = None,
        rotation_deg: float = 8.0,
        scale: float = 1.15,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Run full benchmark.

        Parameters
        ----------
        n_kp      : int — number of SIFT keypoints per image
        solvers   : list of solver names to run ['sqa', 'qaoa', 'classical']
        rotation_deg, scale : transform parameters for synthetic pair

        Returns
        -------
        dict — benchmark report
        """
        if solvers is None:
            solvers = ["sift_ransac", "classical", "classical_sa", "sqa", "qaoa"]

        if verbose:
            print("\n" + "=" * 70)
            print("  CORRESPONDENCE SOLVER BENCHMARK")
            print("  Evaluation against true homography H_true")
            print("=" * 70)

        # ── Generate synthetic pair ───────────────────────────────────────────
        t_gen = time.time()
        pair = _make_synthetic_pair(
            size=self.image_size,
            n_true_matches=self.n_true_matches,
            rotation_deg=rotation_deg,
            scale=scale,
            seed=self.seed,
        )
        t_gen = time.time() - t_gen

        if verbose:
            print(f"\n[Data] Synthetic pair: {self.image_size}×{self.image_size}px, "
                  f"{len(pair['gt_src_xy'])} GT points, "
                  f"rotation={rotation_deg}°, scale={scale:.2f}")

        results = {}

        for solver_name in solvers:
            if verbose:
                print(f"\n[{solver_name.upper()}] Running solver ...")

            if solver_name == "sift_ransac":
                from .classical_baseline import sift_ransac_baseline
                t0 = time.time()
                sr_res = sift_ransac_baseline(pair["src"], pair["ref"])
                t_total = time.time() - t0
                src_xy = sr_res["src_xy"]
                ref_xy = sr_res["ref_xy"]
                n_matches = len(src_xy)
                ev = eval_matches(src_xy, ref_xy, pair["H_true"])
                rmse, n_gated, n_gt = _rmse(src_xy, ref_xy, pair["gt_src_xy"], pair["gt_ref_xy"])
                results[solver_name] = {
                    "n_matches": n_matches,
                    "inliers": ev["inliers"],
                    "precision": ev["precision"],
                    "median_err_px": ev["median_err"],
                    "rmse_px": rmse,
                    "rmse_gated_points": n_gated,
                    "rmse_total_gt_points": n_gt,
                    "runtime_s": t_total,
                    "qubo_energy": None,
                    "qubo_n_vars": 0,
                    "constraint_violation": 0.0,
                    "solver_string": "sift_ransac",
                    "solver_meta": {"solver": "sift_ransac"},
                }
                if verbose:
                    print(f"  Matches    : {n_matches}")
                    print(f"  Precision  : {ev['precision']*100:.1f}% ({ev['inliers']}/{n_matches})")
                    print(f"  Median err : {ev['median_err']:.3f} px")
                    print(f"  Runtime    : {t_total:.3f}s")
                continue

            cfg = {
                "solver": solver_name,
                "num_keypoints": n_kp,
                "sqa_sweeps": 600,   # reduced for benchmark speed
                "sqa_reads": 3,
                "qaoa_p_layers": 2,
                "qaoa_restarts": 2,
                "qaoa_shots": 256,
            }

            from .matcher_qubo import QUBOMatcher
            matcher = QUBOMatcher(config=cfg)

            t0 = time.time()
            result = matcher.match(pair["src"], pair["ref"], gsd_ratio=scale)
            t_total = time.time() - t0

            src_xy = result.src_xy
            ref_xy = result.ref_xy
            n_matches = result.count

            ev = eval_matches(src_xy, ref_xy, pair["H_true"])
            rmse, n_gated, n_gt = _rmse(src_xy, ref_xy, pair["gt_src_xy"], pair["gt_ref_xy"])

            params = result.matcher_params
            solver_meta = params.get("solver_meta", {})
            solver_str = solver_meta.get("solver", solver_name)

            qubo_sol = params.get("qubo_solution")
            qubo_pairs = params.get("qubo_pairs")
            cv_rate = _constraint_violation(qubo_sol, qubo_pairs)

            results[solver_name] = {
                "n_matches": n_matches,
                "inliers": ev["inliers"],
                "precision": ev["precision"],
                "median_err_px": ev["median_err"],
                "rmse_px": rmse,
                "rmse_gated_points": n_gated,
                "rmse_total_gt_points": n_gt,
                "runtime_s": t_total,
                "qubo_energy": params.get("qubo_energy"),
                "linear_cost_energy": solver_meta.get("linear_cost_energy"),
                "qubo_n_vars": params.get("qubo_n_vars"),
                "constraint_violation": cv_rate,
                "solver_string": solver_str,
                "solver_meta": solver_meta,
            }

            if verbose:
                rmse_str = f"{rmse:.3f} ({n_gated}/{n_gt} GT)" if rmse != float("inf") else f"∞ (0/{n_gt} gated)"
                print(f"  Matches    : {n_matches}")
                print(f"  Inliers    : {ev['inliers']}/{n_matches} (precision={ev['precision']*100:.1f}%)")
                print(f"  Median err : {ev['median_err']:.3f} px")
                print(f"  Gated RMSE : {rmse_str}")
                print(f"  Constraint : {cv_rate*100:.1f}% violations")
                print(f"  Runtime    : {t_total:.3f}s")
                print(f"  QUBO energy: {params.get('qubo_energy', 'N/A')}")
                if solver_meta.get("linear_cost_energy") is not None:
                    print(f"  Linear cost: {solver_meta.get('linear_cost_energy')}")
                print(f"  QUBO vars  : {params.get('qubo_n_vars', 'N/A')}")
                print(f"  Solver tag : {solver_str}")

        # ── Summary ───────────────────────────────────────────────────────────
        report = {
            "benchmark": {
                "image_size": self.image_size,
                "n_gt_matches": len(pair["gt_src_xy"]),
                "n_kp_per_image": n_kp,
                "rotation_deg": rotation_deg,
                "scale": scale,
                "seed": self.seed,
                "data_generation_s": t_gen,
            },
            "results": results,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

        if verbose:
            self.print_report(report)

        return report

    @staticmethod
    def print_report(report: Dict[str, Any]) -> None:
        """Print a formatted comparison table."""
        print("\n" + "=" * 105)
        print("  BENCHMARK RESULTS SUMMARY")
        print("=" * 105)
        header = f"  {'Solver':<18} {'Matches':>8} {'Inliers':>8} {'Prec (%)':>9} {'MedErr':>9} {'GatedRMSE':>16} {'Energy':>11} {'Viol (%)':>9} {'Runtime':>9}"
        print(header)
        print("  " + "-" * 103)
        for solver, res in report["results"].items():
            rmse = res.get("rmse_px", float("inf"))
            rmse_s = f"{rmse:.2f}" if rmse != float("inf") else "N/A"
            n_g = res.get("rmse_gated_points", 0)
            n_tot = res.get("rmse_total_gt_points", 0)
            gated_s = f"{rmse_s} ({n_g}/{n_tot})" if n_g > 0 else "N/A"
            energy = res.get("qubo_energy")
            energy_s = f"{energy:.1f}" if energy is not None else "N/A"
            prec = res.get("precision", 0.0) * 100.0
            med_err = res.get("median_err_px", float("inf"))
            med_s = f"{med_err:.2f}" if med_err != float("inf") else "inf"
            cv = res.get("constraint_violation", 0.0) * 100.0
            solver_label = res.get("solver_string", solver)
            if solver == "qaoa" and "fallback" in solver_label:
                solver_display = "qaoa (fallback)"
            else:
                solver_display = solver
            print(
                f"  {solver_display:<18} {res['n_matches']:>8} {res.get('inliers', 0):>8} "
                f"{prec:>8.1f}% {med_s:>9} {gated_s:>16} {energy_s:>11} {cv:>8.1f}% {res['runtime_s']:>8.2f}s"
            )
        print("=" * 105 + "\n")

    @staticmethod
    def save_report(report: Dict[str, Any], path: str) -> None:
        """Save benchmark report as JSON."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)

        def default(o):
            if isinstance(o, np.ndarray):
                return o.tolist()
            if isinstance(o, (np.float32, np.float64, np.floating)):
                return float(o)
            if isinstance(o, (np.int32, np.int64, np.integer)):
                return int(o)
            raise TypeError(f"Not serialisable: {type(o)}")

        with open(out, "w") as f:
            json.dump(report, f, indent=2, default=default)
        print(f"Benchmark report saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quantum QUBO Correspondence Benchmark (SIH 2026 PS-26166)"
    )
    parser.add_argument("--n-kp", type=int, default=60, help="Keypoints per image")
    parser.add_argument(
        "--solver", type=str, default="all",
        choices=["all", "sift_ransac", "classical", "classical_sa", "sqa", "qaoa"],
        help="Solver(s) to run",
    )
    parser.add_argument("--rotation", type=float, default=8.0, help="Rotation degrees")
    parser.add_argument("--scale", type=float, default=1.15, help="Scale factor")
    parser.add_argument("--size", type=int, default=256, help="Image size (square)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="quantum/results/benchmark.json")
    parser.add_argument("-v", "--verbose", action="store_true", default=True)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    solvers = (
        ["sift_ransac", "classical", "classical_sa", "sqa", "qaoa"]
        if args.solver == "all"
        else [args.solver]
    )

    bench = QuantumBenchmark(image_size=args.size, seed=args.seed)
    report = bench.run(
        n_kp=args.n_kp,
        solvers=solvers,
        rotation_deg=args.rotation,
        scale=args.scale,
        verbose=args.verbose,
    )
    bench.save_report(report, args.out)


if __name__ == "__main__":
    main()
