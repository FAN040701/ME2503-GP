"""Zero-depth-leakage representation builders and plug-and-play point selectors.

Implements the four-level geometric information ladder from the exact same
single-view observation O = (D, K, Omega):
  Level 1: U_b      - projection-only rays (zero depth leakage; 2D-FPS + 2D-only norm)
  Level 2: P_hat_b  - unit-sphere normalized 3D XYZ (3D shape without physical scale)
  Level 3: P_b      - metric 3D XYZ (100-mm physical scale preserved)
  Level 4: P_b^geo  - metric local triangle + unsigned PCA normal relations
"""
from __future__ import annotations

import hashlib
import numpy as np
from numba import njit
from scipy.spatial import cKDTree

from me2503_gp.prepare import fps_order


def extract_uv_rays(xyz_100mm: np.ndarray, centroid_mm: np.ndarray) -> np.ndarray:
    """Recover exact normalized camera-plane rays (u_norm, v_norm) = (X/Z, Y/Z).

    In `me2503_gp/prepare.py`, back-projection computes:
        X = (u - cx) / fx * Z,  Y = (v - cy) / fy * Z,  xyz = (XYZ - centroid) / 100.
    Hence (X/Z, Y/Z) equals ((u - cx)/fx, (v - cy)/fy) identically up to fp32 rounding.
    """
    cam_mm = xyz_100mm.astype(np.float64) * 100.0 + np.asarray(centroid_mm, dtype=np.float64)[None, :]
    z = np.maximum(cam_mm[:, 2:3], 1e-6)
    uv = cam_mm[:, :2] / z
    return uv.astype(np.float32)


@njit(cache=True)
def fps_2d_order(uv: np.ndarray, k: int = 512) -> np.ndarray:
    """Deterministic, 100% depth-blind 2D FPS on normalized image-plane coordinates.

    Starts from the pixel farthest from the 2D centroid of `uv` (mirroring the
    3D `fps_order` convention while never accessing depth Z).
    """
    n = len(uv)
    k_eff = min(k, n)
    result = np.empty(k_eff, np.int32)
    dist = np.full(n, np.float32(1e30))
    selected = np.zeros(n, np.bool_)

    cx = np.float32(0.0)
    cy = np.float32(0.0)
    for i in range(n):
        cx += uv[i, 0]
        cy += uv[i, 1]
    cx /= np.float32(max(n, 1))
    cy /= np.float32(max(n, 1))

    far = 0
    far_norm = np.float32(-1.0)
    for i in range(n):
        dx = uv[i, 0] - cx
        dy = uv[i, 1] - cy
        d2 = dx * dx + dy * dy
        if d2 > far_norm:
            far_norm = d2
            far = i

    for j in range(k_eff):
        result[j] = far
        selected[far] = True
        fx = uv[far, 0]
        fy = uv[far, 1]
        nxt = 0
        best = np.float32(-1.0)
        for i in range(n):
            dx = uv[i, 0] - fx
            dy = uv[i, 1] - fy
            d2 = dx * dx + dy * dy
            if d2 < dist[i]:
                dist[i] = d2
            if (not selected[i]) and dist[i] > best:
                best = dist[i]
                nxt = i
        far = nxt
    return result


def build_projection_u(uv_sel: np.ndarray, mode: str = "norm") -> np.ndarray:
    """Construct zero-depth-leakage U_b from selected 2D ray coordinates `(b, 2)`.

    Modes:
      - `norm`: Center by 2D centroid of `uv_sel` and divide by 2D max radius of
        `uv_sel` (pure 2D silhouette shape; zero depth, zero apparent size).
      - `ang`: Center by 2D centroid of `uv_sel` only and apply fixed constant
        factor 10.0 (preserves apparent angular scale in radians; zero depth).
    The 3rd coordinate is strictly set to 0.0 to match 3D network capacity.
    """
    uv = np.asarray(uv_sel, dtype=np.float64)
    if uv.ndim != 2 or uv.shape[1] != 2:
        raise ValueError(f"Expected (b, 2) array, got {uv.shape}")
    centered = uv - uv.mean(axis=0, keepdims=True)
    if mode == "norm":
        radius = float(np.linalg.norm(centered, axis=1).max())
        scaled = centered / max(radius, 1e-8)
    elif mode == "ang":
        scaled = centered * 10.0
    else:
        raise ValueError(f"Unknown U_b mode: {mode}")
    out = np.zeros((len(uv), 3), dtype=np.float32)
    out[:, :2] = scaled.astype(np.float32)
    return out


def build_projection_u_from_depth(
    depth: np.ndarray,
    K: np.ndarray,
    mask: np.ndarray,
    budget: int,
    mode: str = "norm",
) -> tuple[np.ndarray, np.ndarray]:
    """Direct observation-level constructor O=(D,K,Omega) -> (U_b, pixel_indices).

    Notice `depth` is accepted only to verify the same valid mask Omega (finite & >0);
    no depth value is ever read into pixel ordering or coordinates.
    """
    valid = mask & np.isfinite(depth) & (depth > 0)
    v, u = np.nonzero(valid)
    uv = np.stack(((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]), axis=1).astype(np.float32)
    order = fps_2d_order(uv, k=budget)
    return build_projection_u(uv[order], mode=mode), order


def build_scale_free_p(xyz_sel: np.ndarray) -> np.ndarray:
    """Unit-sphere normalized 3D point cloud (retains 3D shape, removes physical scale)."""
    pts = np.asarray(xyz_sel, dtype=np.float64)
    centered = pts - pts.mean(axis=0, keepdims=True)
    radius = float(np.linalg.norm(centered, axis=1).max())
    return (centered / max(radius, 1e-8)).astype(np.float32)


def build_metric_p(xyz_sel: np.ndarray) -> np.ndarray:
    """Centered 3D point cloud preserving physical 100-mm scale."""
    pts = np.asarray(xyz_sel, dtype=np.float64)
    return (pts - pts.mean(axis=0, keepdims=True)).astype(np.float32)


def random_order(n: int, k: int, identity: str) -> np.ndarray:
    """Deterministic SHA256-seeded uniform random order of `k` unique indices in `[0, n)`."""
    seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    return rng.permutation(n)[: min(k, n)].astype(np.int32)


def raw_fps_order(xyz: np.ndarray, k: int = 512) -> np.ndarray:
    """3D FPS directly on observed valid points without SOR or CC filtering."""
    return fps_order(np.ascontiguousarray(xyz, dtype=np.float32), min(k, len(xyz)))


def sor_fps_order(xyz: np.ndarray, k: int = 512) -> np.ndarray:
    """Statistical Outlier Removal (k=16, mean+2sd) followed by 3D FPS (no CC)."""
    pts = np.ascontiguousarray(xyz, dtype=np.float32)
    dist, _ = cKDTree(pts).query(pts, k=min(17, len(pts)), workers=1)
    density = dist[:, 1:].mean(axis=1)
    inliers = np.flatnonzero(density <= density.mean() + 2.0 * density.std())
    if len(inliers) < min(k, len(pts)):
        inliers = np.arange(len(pts))
    return inliers[fps_order(pts[inliers], min(k, len(inliers)))].astype(np.int32)
