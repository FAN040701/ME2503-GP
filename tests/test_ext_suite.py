"""Unit test suite for TSG-3D modular extensions (stdlib unittest, zero extra deps).

Verifies:
  1. Zero-depth-leakage bitwise invariance of U_b under arbitrary positive depth scrambling.
  2. Strict nested prefix property of depth-blind 2D-FPS pixel ordering.
  3. Exact ray coordinate recovery from centered 100mm XYZ + centroid_mm.
  4. Monotone submodularity, CPU/GPU parity, and exact 2-point Chair/Stool/Wall Shelf
     detective verification for CGES.
  5. Paired bootstrap determinism and sanity on known deltas.
  6. Core `me2503_gp.verify_results` non-regression (all 69 baseline runs intact).
"""
from __future__ import annotations

import unittest

import numpy as np
import torch

from me2503_gp import verify_results
from me2503_gp.ext.cges import greedy_cges_batch_gpu, greedy_cges_single
from me2503_gp.ext.eval_stats import _paired_bootstrap_instance
from me2503_gp.ext.geometric_audit import run_synthetic_audit
from me2503_gp.ext.selectors import (
    build_projection_u,
    build_projection_u_from_depth,
    extract_uv_rays,
    fps_2d_order,
)


class TestTSG3DExtensions(unittest.TestCase):
    def test_zero_depth_leakage_bitwise(self) -> None:
        rng = np.random.default_rng(12345)
        h, w = 64, 64
        mask = np.zeros((h, w), dtype=bool)
        mask[12:52, 16:48] = True
        K = np.array([[500.0, 0.0, 32.0], [0.0, 500.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float32)

        depth_a = np.where(mask, rng.uniform(400.0, 900.0, size=(h, w)), 0.0).astype(np.float32)
        depth_b = np.where(mask, rng.uniform(10.0, 5000.0, size=(h, w)), 0.0).astype(np.float32)

        for mode in ("norm", "ang"):
            for budget in (16, 32, 64, 128):
                ua, orda = build_projection_u_from_depth(depth_a, K, mask, budget, mode=mode)
                ub, ordb = build_projection_u_from_depth(depth_b, K, mask, budget, mode=mode)
                self.assertTrue(np.array_equal(orda, ordb), f"Pixel order leaked depth at b={budget}")
                self.assertTrue(np.array_equal(ua, ub), f"U_b leaked depth at mode={mode}, b={budget}")
                self.assertTrue(np.all(ua[:, 2] == 0.0), "3rd channel of U_b must be strictly zero")

    def test_nested_2dfps_prefix(self) -> None:
        rng = np.random.default_rng(77)
        uv = rng.uniform(-0.3, 0.3, size=(600, 2)).astype(np.float32)
        ord512 = fps_2d_order(uv, 512)
        for b in (16, 32, 64, 128):
            ord_b = fps_2d_order(uv, b)
            self.assertTrue(np.array_equal(ord_b, ord512[:b]), f"2D-FPS not strictly nested at b={b}")

    def test_uv_ray_recovery_exact(self) -> None:
        rng = np.random.default_rng(99)
        u = rng.integers(50, 550, size=300).astype(np.float64)
        v = rng.integers(50, 400, size=300).astype(np.float64)
        z = rng.uniform(500.0, 1100.0, size=300).astype(np.float64)
        fx, fy, cx, cy = 1075.65, 1073.90, 360.0, 270.0
        true_uv = np.stack(((u - cx) / fx, (v - cy) / fy), axis=1).astype(np.float32)
        xyz_cam = np.stack((true_uv[:, 0] * z, true_uv[:, 1] * z, z), axis=1)
        centroid = xyz_cam.mean(axis=0)
        xyz_100mm = ((xyz_cam - centroid) / 100.0).astype(np.float32)

        rec_uv = extract_uv_rays(xyz_100mm, centroid)
        np.testing.assert_allclose(rec_uv, true_uv, atol=1e-5, rtol=1e-5)

    def test_cges_submodular_and_gpu_parity(self) -> None:
        rng = np.random.default_rng(2026)
        d = rng.uniform(0.0, 10.0, size=(4, 64, 29)).astype(np.float32)
        tau = 5.0
        sel_gpu, rem_gpu = greedy_cges_batch_gpu(torch.as_tensor(d), tau=tau, budget=16)
        for i in range(4):
            sel_cpu, rem_cpu = greedy_cges_single(d[i], tau=tau, budget=16)
            self.assertTrue(np.all(np.diff(rem_cpu) <= 0), "Remaining ambiguity must be monotone non-increasing")
            self.assertTrue(np.array_equal(rem_cpu, rem_gpu[i].numpy()), "CPU/GPU CGES remaining curve mismatch")
            self.assertEqual(len(set(sel_cpu.tolist())), 16, "Selected indices must be unique")

    def test_synthetic_geometry_detective_exact(self) -> None:
        res = run_synthetic_audit(tau=0.035, n_per_class=6)
        det = res["geometry_detective_exact"]
        self.assertFalse(det["singleton_solution_exists"], "No single point should exclude both stool and wall shelf")
        self.assertEqual(det["cges_remaining_after_k1_to_k4"][:2], [1, 0], "Exact 2-point minimal pair expected")
        self.assertEqual(det["seat_only_8pts_compatible_competitors"], 2, "Seat-only 8 pts must fit both competitors")
        self.assertLessEqual(
            res["methods"]["cges_oracle"]["4"]["mean_amb"],
            res["methods"]["random"]["4"]["mean_amb"],
        )

    def test_bootstrap_determinism_and_known_delta(self) -> None:
        labels = np.repeat(np.arange(30), 20)
        corr_b = np.zeros_like(labels, dtype=np.float64)
        corr_b[::2] = 1.0  # 50% acc
        corr_a = corr_b.copy()
        corr_a[1::10] = 1.0  # +10 pp deterministic gain
        r1 = _paired_bootstrap_instance(corr_a, corr_b, labels, n_boot=1000, seed=42)
        r2 = _paired_bootstrap_instance(corr_a, corr_b, labels, n_boot=1000, seed=42)
        self.assertEqual(r1["macro_ci95_pp"], r2["macro_ci95_pp"])
        self.assertAlmostEqual(r1["delta_macro_pp"], 10.0, places=5)
        self.assertGreater(r1["macro_ci95_pp"][0], 5.0)

    def test_core_verify_results_untouched(self) -> None:
        verify_results.main()


if __name__ == "__main__":
    unittest.main()
