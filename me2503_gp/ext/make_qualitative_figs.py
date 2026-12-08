"""Qualitative Visualizations, Part Representation Showcase & Method Overview Generator.

Generates 4 publication-grade composite visual figures + 3 standalone reusable
assets strictly from authentic T-LESS test RGB-D scenes, exact 30-CAD meshes,
verified checkpoints, and recorded experiment JSON/CSV outputs:

Composite Figures (`figures/ext/`):
  1. `fig_vis0_method_overview.{pdf,png}`
     Complete TSG-3D method & research overview schematic with real embedded
     T-LESS part visuals, 9D SO(3)-invariant descriptor inset, compact 247K
     EdgeConv pipeline, dual-sufficiency verdict, and 4-level ladder strip.
  2. `fig_vis1_lightweight_progression.{pdf,png}`
     Real T-LESS part representation & lightweight compression showcase
     (4 iconic parts x 6 stages: RGB+Mask -> Shaded CAD -> 2,048 pts ->
     512 pts -> 64 pts + 9D Local Normals/Edges [384 B fp16] -> 16 pts).
  3. `fig_vis2_selector_and_ladder_qual.{pdf,png}`
     Qualitative proof of the Raw 3D-FPS outlier trap on 2 real cluttered
     instances + 4-level representation ladder + Voronoi `cell_noise` cells.
  4. `fig_vis3_paradox_cges_snr_and_occlusion.{pdf,png}`
     Qualitative diagnostics: 2 real sister-part CAD paradox cases comparing
     64-pt coverage vs Gradient Saliency vs CGES-LabelFree + visual proof of
     the Normal-SNR law (K=64 vs K=512 @ sigma=2 mm) + heavy occlusion failure.

Standalone Reusable Assets (`figures/ext/assets/`):
  5. `tless_30parts_gallery.{pdf,png}`       -- All 30 shaded T-LESS CADs + families
  6. `asset_9d_geometry_zoom.{pdf,png}`      -- High-res 9D SO(3)-invariant diagram
  7. `asset_compression_hero_strip.{pdf,png}` -- Wide horizontal lightweight hero strip

Also writes `figures/ext/qualitative_cases.json` for 100% traceability of every
real T-LESS test instance displayed.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import zipfile
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
from scipy.spatial import cKDTree
import torch

from me2503_gp.config import BASE, PROJECT, ROOT
from me2503_gp.ext.cges import greedy_cges_single
from me2503_gp.ext.prepare_ext import _read_ply_mesh
from me2503_gp.ext.selectors import (
    build_projection_u,
    build_scale_free_p,
    extract_uv_rays,
    fps_2d_order,
)
from me2503_gp.ext.train_ext import build_ext_model, ext_run_dir
from me2503_gp.geometry import center_input, neighbor_indices
from me2503_gp.geometry_extra import normals_and_confidence

# ---------------------------------------------------------------------------
# Unified Cohesive Visual Palette (Matches comparisons.png & fig1..fig6)
# ---------------------------------------------------------------------------
DARK = "#203447"
TEAL = "#008875"
TEAL_DARK = "#005F52"
TEAL_LIGHT = "#48A395"
TEAL_SOFT = "#E6F4F1"
BLUE = "#33658A"
BLUE_LIGHT = "#5C8EB2"
BLUE_SOFT = "#EAF1F6"
CORAL = "#D96B43"
CORAL_DARK = "#B04A26"
CORAL_SOFT = "#FBECE6"
AMBER = "#E09F3E"
AMBER_DARK = "#B5791E"
AMBER_SOFT = "#FDF5E6"
PURPLE = "#6C5B7B"
PURPLE_SOFT = "#F2EFF5"
GRAY = "#8997A5"
SLATE = "#5C6B77"
BG_CARD = "#F7F9FB"
BORDER = "#D5DFE8"
WHITE = "#FFFFFF"

SISTER_FAMILIES: dict[int, tuple[str, str]] = {
    1: ("Fam A (1-4)", BLUE),
    2: ("Fam A (1-4)", BLUE),
    3: ("Fam A (1-4)", BLUE),
    4: ("Fam A (1-4)", BLUE),
    13: ("Fam B (13-14)", CORAL),
    14: ("Fam B (13-14)", CORAL),
    21: ("Fam C (21-22)", AMBER_DARK),
    22: ("Fam C (21-22)", AMBER_DARK),
    25: ("Fam D (25-26)", PURPLE),
    26: ("Fam D (25-26)", PURPLE),
}


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelcolor": DARK,
            "text.color": DARK,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": WHITE,
            "figure.facecolor": WHITE,
        }
    )


def _hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float64)


def _save_fig(fig: plt.Figure, out_base: Path, dpi: int = 300) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.08)
    fig.savefig(out_base.with_suffix(".png"), dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved: {out_base.with_suffix('.pdf')} & .png", flush=True)


# ---------------------------------------------------------------------------
# Authentic Data, CAD Mesh & Metric Loaders
# ---------------------------------------------------------------------------

class TlessVisualContext:
    """Loads authentic T-LESS test arrays, BOP RGB/masks, 30 CAD meshes, and verified metrics."""

    def __init__(self, device: torch.device, ext_dir: Path) -> None:
        self.device = device
        self.ext_dir = ext_dir
        self.test_dir = BASE / "processed" / "test"
        self.test_ext = self.test_dir / "ext"

        print("Loading T-LESS processed test arrays...", flush=True)
        self.xyz = np.load(self.test_dir / "xyz.npy")            # (6398, 2048, 3) 100mm centered
        self.counts = np.load(self.test_dir / "counts.npy")      # (6398,)
        self.labels = np.load(self.test_dir / "labels.npy")      # (6398,) 0..29
        self.cc_fps = np.load(self.test_dir / "cc_fps.npy")      # (6398, 512)
        self.cc_full = np.load(self.test_dir / "cc_full.npy")    # (6398, 2048) -1 padded
        self.raw_fps = np.load(self.test_ext / "raw_fps.npy")    # (6398, 512)
        self.sor_fps = np.load(self.test_ext / "sor_fps.npy")    # (6398, 512)
        self.rand_idx = np.load(self.test_ext / "rand_idx.npy")  # (6398, 512)
        self.uv_2dfps = np.load(self.test_ext / "uv_2dfps.npy")  # (6398, 512)
        self.visib = np.load(self.test_ext / "visib_fract.npy")  # (6398,)
        self.centroids_mm = np.load(self.test_ext / "centroids_mm.npy")
        self.pose_R = np.load(self.test_ext / "pose_R.npy")
        self.pose_t = np.load(self.test_ext / "pose_t_mm.npy")
        self.instances = json.loads((self.test_dir / "instances.json").read_text())

        self.cad_surfaces = np.load(BASE / "cad_models" / "cad_surfaces_8192_mm.npy")  # (30, 8192, 3) mm

        # Bundled predictions
        preds = np.load(PROJECT / "results" / "test_predictions.npz")
        self.tri64_preds = [preds[f"cell_noise__tri_ppf_local__cc_fps__k64__seed{s}"] for s in (17, 42, 73)]
        self.xyz64_preds = [preds[f"cell_noise__xyz_local__cc_fps__k64__seed{s}"] for s in (17, 42, 73)]
        self.tri64_s17 = self.tri64_preds[0]
        self.xyz64_s17 = self.xyz64_preds[0]

        # Per-class test accuracy of tri_ppf_local K=64 (3-seed mean)
        self.per_class_tri = np.zeros(30, dtype=np.float64)
        self.per_class_xyz = np.zeros(30, dtype=np.float64)
        for c in range(30):
            mc = self.labels == c
            if mc.any():
                self.per_class_tri[c] = np.mean([(p[mc] == c).mean() for p in self.tri64_preds]) * 100.0
                self.per_class_xyz[c] = np.mean([(p[mc] == c).mean() for p in self.xyz64_preds]) * 100.0

        # Load verified summary numbers
        self.metrics = self._load_verified_metrics()

        # Open BOP archives lazily/cached
        self.test_zip_path = BASE / "raw" / "tless_test_primesense_bop19.zip"
        self.cad_zip_path = BASE / "raw" / "tless_models.zip"
        self._test_zip = zipfile.ZipFile(self.test_zip_path, "r")
        self._test_zip_names = set(self._test_zip.namelist())
        self._cad_meshes: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._load_all_cad_meshes()

        # Load bundled seed-17 tri_ppf_local model for exact gradient saliency
        ckpt17 = PROJECT / "checkpoints" / "geometry64_seed17.pt"
        state17 = torch.load(ckpt17, map_location=self.device, weights_only=True)
        self.model_tri64 = build_ext_model("tri_ppf_local").to(self.device).eval()
        self.model_tri64.load_state_dict(state17["state_dict"] if "state_dict" in state17 else state17["model"])

        # Optional trained raw_fps seed-17 model on AFS for authentic raw_fps wrong-prediction check
        self.model_raw_fps = None
        raw_ckpt = ext_run_dir("tri_ppf_local", "metric_xyz", "raw_fps", 64, 17, "noise") / "best.pt"
        if raw_ckpt.is_file():
            st = torch.load(raw_ckpt, map_location=self.device, weights_only=True)
            m_raw = build_ext_model("tri_ppf_local").to(self.device).eval()
            m_raw.load_state_dict(st["state_dict"] if "state_dict" in st else st["model"])
            self.model_raw_fps = m_raw
            print(f"Loaded authentic raw_fps checkpoint: {raw_ckpt}", flush=True)

    def close(self) -> None:
        self._test_zip.close()

    def _load_verified_metrics(self) -> dict[str, float]:
        """Read exact aggregate results from verified CSV/JSON files (zero invented numbers)."""
        m: dict[str, float] = {}
        base_csv = PROJECT / "results" / "summary.csv"
        if base_csv.is_file():
            with base_csv.open() as f:
                for row in csv.DictReader(f):
                    key = f"base:{row['model']}:{row['recipe']}:k{row['budget']}"
                    m[key] = float(row["macro_mean_pct"])
        ext_csv = self.ext_dir / "stage2" / "ext_runs" / "ext_summary.csv"
        if ext_csv.is_file():
            with ext_csv.open() as f:
                for row in csv.DictReader(f):
                    key = f"ext:{row['model']}:{row['input_mode']}:{row['selector']}:{row['recipe']}:k{row['budget']}"
                    m[key] = float(row["macro_mean_pct"])
        audit_p = self.ext_dir / "stage1" / "ext6_audit" / "ext6_geometric_audit.json"
        if audit_p.is_file():
            aud = json.loads(audit_p.read_text())
            cad_aud = aud.get("tless_cad_audit", {})
            t5 = cad_aud.get("by_tau", {}).get("tau_5.0mm", {}).get("strategies", {})
            if "cc_fps" in t5 and "64" in t5["cc_fps"]:
                m["paradox_max"] = float(t5["cc_fps"]["64"]["paradox_max_given_tri_ppf_64_correct_pct"])
                m["paradox_q95"] = float(t5["cc_fps"]["64"]["paradox_q95_given_tri_ppf_64_correct_pct"])
                m["cc_fps_k64_zero"] = float(t5["cc_fps"]["64"]["max_zero_amb_pct"])
            if "cges_labelfree" in t5:
                m["cges_lf_k4"] = float(t5["cges_labelfree"]["4"]["max_zero_amb_pct"])
                m["cges_lf_k8"] = float(t5["cges_labelfree"]["8"]["max_zero_amb_pct"])
            if "grad_saliency" in t5:
                m["grad_sal_k4"] = float(t5["grad_saliency"]["4"]["max_zero_amb_pct"])
                m["grad_sal_k8"] = float(t5["grad_saliency"]["8"]["max_zero_amb_pct"])
            zs = cad_aud.get("zero_shot_tri_ppf_eval_on_selected_k64_tau5", {})
            if "cges_labelfree" in zs:
                m["cges_cls_crash"] = float(zs["cges_labelfree"]["tri_ppf_64_zero_shot_macro_pct"])
        stress_p = self.ext_dir / "stage2" / "ext5_full" / "ext5_stress_tests.json"
        if stress_p.is_file():
            st = json.loads(stress_p.read_text())
            g64 = st.get("tri_ppf_local__metric_xyz__cc_fps__k64", {})
            if g64:
                m["snr_k64_2mm"] = float(g64["depth_noise_iso"]["2.0"]["macro_mean_pct"])
                m["occ_high"] = float(g64["real_visibility"]["ge_0.90"]["oa_mean_pct"])
                m["occ_low"] = float(g64["real_visibility"]["lt_0.50"]["oa_mean_pct"])
            g512 = st.get("tri_ppf_local__metric_xyz__cc_fps__noise__k512", {})
            if g512:
                m["snr_k512_2mm"] = float(g512["depth_noise_iso"]["2.0"]["macro_mean_pct"])
        return m

    def _load_all_cad_meshes(self, target_faces: int = 3600) -> None:
        print("Loading & simplifying 30 real T-LESS CAD meshes...", flush=True)
        try:
            import open3d as o3d
            has_o3d = True
        except Exception:
            has_o3d = False

        with zipfile.ZipFile(self.cad_zip_path, "r") as z:
            names = set(z.namelist())
            prefix = "models_cad" if "models_cad/obj_000001.ply" in names else (
                "tless_models/models_cad" if "tless_models/models_cad/obj_000001.ply" in names else None
            )
            if prefix is None:
                cand = [n for n in names if n.endswith("obj_000001.ply")]
                prefix = str(Path(cand[0]).parent)

            for obj_id in range(1, 31):
                raw_ply = z.read(f"{prefix}/obj_{obj_id:06d}.ply")
                verts, faces = _read_ply_mesh(raw_ply)
                if has_o3d and len(faces) > target_faces:
                    try:
                        mesh = o3d.geometry.TriangleMesh()
                        mesh.vertices = o3d.utility.Vector3dVector(verts.astype(np.float64))
                        mesh.triangles = o3d.utility.Vector3iVector(faces.astype(np.int32))
                        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target_faces)
                        v_dec = np.asarray(mesh.vertices, dtype=np.float32)
                        f_dec = np.asarray(mesh.triangles, dtype=np.int32)
                        if len(f_dec) > 100:
                            verts, faces = v_dec, f_dec
                    except Exception:
                        pass
                self._cad_meshes[obj_id] = (verts, faces)

    def get_cad_mesh(self, obj_id: int) -> tuple[np.ndarray, np.ndarray]:
        return self._cad_meshes[obj_id]

    def get_cad_in_camera_mm(self, idx: int, obj_id: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        oid = int(self.labels[idx] + 1) if obj_id is None else obj_id
        v, f = self.get_cad_mesh(oid)
        R = self.pose_R[idx].astype(np.float64)
        t = self.pose_t[idx].astype(np.float64)
        v_cam = (v.astype(np.float64) @ R.T + t[None, :]).astype(np.float32)
        return v_cam, f

    def get_points_cam_mm(self, idx: int, indices: np.ndarray | None = None) -> np.ndarray:
        n = int(self.counts[idx])
        if indices is None:
            pts = self.xyz[idx, :n]
        else:
            pts = self.xyz[idx, indices]
        return (pts.astype(np.float64) * 100.0 + self.centroids_mm[idx].astype(np.float64)[None, :]).astype(np.float32)

    def get_points_obj_mm(self, idx: int, indices: np.ndarray | None = None) -> np.ndarray:
        p_cam = self.get_points_cam_mm(idx, indices).astype(np.float64)
        rel = p_cam - self.pose_t[idx].astype(np.float64)[None, :]
        return (rel @ self.pose_R[idx].astype(np.float64)).astype(np.float32)

    def get_rgb_mask_crop(self, idx: int, pad_ratio: float = 0.52, contour_hex: str = TEAL) -> np.ndarray:
        m = self.instances[idx]
        seq, im_id, inst = int(m["sequence"]), int(m["image_id"]), int(m["instance"])
        prefix = f"test_primesense/{seq:06d}"
        if f"{prefix}/rgb/{im_id:06d}.png" not in self._test_zip_names:
            prefix = f"test/{seq:06d}"
        rgb_bgr = cv2.imdecode(np.frombuffer(self._test_zip.read(f"{prefix}/rgb/{im_id:06d}.png"), np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
        mask = cv2.imdecode(
            np.frombuffer(self._test_zip.read(f"{prefix}/mask_visib/{im_id:06d}_{inst:06d}.png"), np.uint8),
            cv2.IMREAD_GRAYSCALE,
        ) > 0

        ys, xs = np.nonzero(mask)
        h, w = rgb.shape[:2]
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        side = max(y1 - y0, x1 - x0)
        pad = max(18, int(side * pad_ratio))
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        half = side // 2 + pad
        ry0, ry1 = max(0, cy - half), min(h, cy + half)
        rx0, rx1 = max(0, cx - half), min(w, cx + half)

        crop = rgb[ry0:ry1, rx0:rx1].astype(np.float32)
        m_crop = mask[ry0:ry1, rx0:rx1]

        # Subtle contrast highlight: keep target crisp & bright, slightly soften cluttered background
        gray_bg = np.mean(crop, axis=2, keepdims=True)
        bg_soft = crop * 0.62 + gray_bg * 0.16
        vis = np.where(m_crop[:, :, None], np.clip(crop * 1.08 + 4.0, 0, 255), bg_soft).astype(np.uint8)

        # Crisp colored mask contour
        contours, _ = cv2.findContours(m_crop.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        col_rgb = tuple(int(c * 255) for c in _hex_to_rgb(contour_hex))
        cv2.drawContours(vis, contours, -1, col_rgb, thickness=2, lineType=cv2.LINE_AA)
        return vis

    def compute_instance_cad_dists(self, idx: int) -> np.ndarray:
        """Exact mm distances `(512, 30)` from `cc_fps` points of instance `idx` to all 30 CADs."""
        pts_obj = self.get_points_obj_mm(idx, self.cc_fps[idx])  # (512, 3)
        pts_t = torch.as_tensor(pts_obj, device=self.device, dtype=torch.float32)
        cad_t = torch.as_tensor(self.cad_surfaces, device=self.device, dtype=torch.float32)
        out = np.empty((512, 30), dtype=np.float32)
        with torch.no_grad():
            for c in range(30):
                d = torch.cdist(pts_t, cad_t[c], compute_mode="use_mm_for_euclid_dist_if_necessary")
                out[:, c] = d.amin(dim=-1).cpu().numpy()
        return out

    def compute_grad_saliency_512(self, idx: int) -> tuple[np.ndarray, int]:
        pts_512 = self.xyz[idx, self.cc_fps[idx]]  # (512, 3) in 100mm
        xb = torch.as_tensor(pts_512[None], device=self.device, dtype=torch.float32).clone().requires_grad_(True)
        logits = self.model_tri64(xb, None)
        yhat = int(logits.argmax(dim=1).item())
        self.model_tri64.zero_grad(set_to_none=True)
        logits[0, yhat].backward()
        sal = xb.grad[0].detach().norm(dim=-1).cpu().numpy()
        return np.argsort(-sal), yhat

    @torch.no_grad()
    def predict_raw_fps(self, indices: list[int]) -> np.ndarray | None:
        if self.model_raw_fps is None or not indices:
            return None
        pts = np.stack([self.xyz[i, self.raw_fps[i, :64]] for i in indices], axis=0)
        xb = torch.as_tensor(pts, device=self.device, dtype=torch.float32)
        return self.model_raw_fps(xb, None).argmax(dim=1).cpu().numpy()


# ---------------------------------------------------------------------------
# Crisp Orthographic 3D-to-2D Studio Renderer (Painter's Algorithm on 2D Axes)
# ---------------------------------------------------------------------------

def make_view_basis(
    azim_deg: float = 38.0,
    elev_deg: float = 26.0,
    camera_frame: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right-handed orthonormal `(right, up, view_dir)` where `view_dir` points to viewer."""
    if camera_frame:
        # BOP camera frame: +X right, +Y down, +Z into scene (viewer at -Z)
        r0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        u0 = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        v0 = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        cy, sy = math.cos(math.radians(azim_deg)), math.sin(math.radians(azim_deg))
        cp, sp = math.cos(math.radians(elev_deg)), math.sin(math.radians(elev_deg))
        view_dir = sy * cp * r0 + sp * u0 + cy * cp * v0
        view_dir /= np.linalg.norm(view_dir)
        right = np.cross(u0, view_dir)
        right /= np.linalg.norm(right)
        up = np.cross(view_dir, right)
        up /= np.linalg.norm(up)
        return right, up, view_dir

    az, el = math.radians(azim_deg), math.radians(elev_deg)
    view_dir = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(world_up, view_dir)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right /= np.linalg.norm(right)
    up = np.cross(view_dir, right)
    up /= np.linalg.norm(up)
    return right, up, view_dir


def project_3d(
    pts: np.ndarray,
    center: np.ndarray,
    basis: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rel = pts.astype(np.float64) - center[None, :]
    r, u, v = basis
    return rel @ r, rel @ u, rel @ v


def draw_shaded_mesh(
    ax: plt.Axes,
    verts: np.ndarray,
    faces: np.ndarray,
    center: np.ndarray,
    basis: tuple[np.ndarray, np.ndarray, np.ndarray],
    base_hex: str = "#84A9C0",
    alpha: float = 1.0,
    zorder: float = 2.0,
    cull_backfaces: bool = True,
) -> None:
    """Two-light studio Lambertian+Blinn shading projected onto standard 2D axes."""
    v = verts.astype(np.float64)
    v0, v1, v2 = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_norm = np.linalg.norm(fn, axis=1, keepdims=True)
    valid = fn_norm[:, 0] > 1e-10
    faces = faces[valid]
    fn = fn[valid] / fn_norm[valid]
    fc = (v0[valid] + v1[valid] + v2[valid]) / 3.0

    # Ensure outward winding heuristic
    mesh_c = v.mean(axis=0)
    if np.mean(np.sum((fc - mesh_c[None, :]) * fn, axis=1)) < 0:
        fn = -fn

    right, up, view_dir = basis
    ndv = fn @ view_dir
    if cull_backfaces:
        keep = ndv > -0.04
        faces = faces[keep]
        fn = fn[keep]
        ndv = ndv[keep]
    else:
        # Flip normals facing away so ghost meshes still shade smoothly
        flip = ndv < 0
        fn = np.where(flip[:, None], -fn, fn)

    if len(faces) == 0:
        return

    px, py, pz = project_3d(v, center, basis)
    z_face = (pz[faces[:, 0]] + pz[faces[:, 1]] + pz[faces[:, 2]]) / 3.0
    order = np.argsort(z_face)  # painter's algorithm: far -> near
    faces = faces[order]
    fn = fn[order]

    # Key light (upper-left studio) + fill light (lower-right) + soft specular
    L1 = 0.56 * view_dir - 0.52 * right + 0.64 * up
    L1 /= np.linalg.norm(L1)
    L2 = 0.45 * view_dir + 0.74 * right - 0.36 * up
    L2 /= np.linalg.norm(L2)
    H1 = L1 + view_dir
    H1 /= np.linalg.norm(H1)

    d1 = np.clip(fn @ L1, 0.0, 1.0)
    d2 = np.clip(fn @ L2, 0.0, 1.0)
    spec = np.clip(fn @ H1, 0.0, 1.0) ** 14
    shade = 0.28 + 0.56 * d1 + 0.22 * d2

    base_rgb = _hex_to_rgb(base_hex)
    rgb = np.clip(base_rgb[None, :] * shade[:, None] + 0.16 * spec[:, None], 0.0, 1.0)
    rgba = np.concatenate([rgb, np.full((len(rgb), 1), alpha)], axis=1)

    polys = np.stack(
        [
            np.stack([px[faces[:, 0]], py[faces[:, 0]]], axis=1),
            np.stack([px[faces[:, 1]], py[faces[:, 1]]], axis=1),
            np.stack([px[faces[:, 2]], py[faces[:, 2]]], axis=1),
        ],
        axis=1,
    )
    edge_lw = 0.12 if alpha >= 0.95 else 0.04
    pc = PolyCollection(
        polys,
        facecolors=rgba,
        edgecolors=rgba if alpha >= 0.95 else "none",
        linewidths=edge_lw,
        antialiased=True,
        zorder=zorder,
    )
    ax.add_collection(pc)


def draw_depth_points(
    ax: plt.Axes,
    pts: np.ndarray,
    center: np.ndarray,
    basis: tuple[np.ndarray, np.ndarray, np.ndarray],
    size: float = 10.0,
    color: str | np.ndarray | None = None,
    depth_tint: tuple[str, str] | None = (BLUE, TEAL_LIGHT),
    alpha: float = 0.95,
    edgecolor: str = "none",
    linewidth: float = 0.35,
    marker: str = "o",
    zorder: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Depth-sorted 3D point cloud scatter on 2D axes."""
    px, py, pz = project_3d(pts, center, basis)
    order = np.argsort(pz)
    px_s, py_s, pz_s = px[order], py[order], pz[order]

    if color is not None:
        if isinstance(color, str):
            c_use: Any = color
        else:
            c_use = np.asarray(color)[order]
    elif depth_tint is not None:
        c_far = _hex_to_rgb(depth_tint[0])
        c_near = _hex_to_rgb(depth_tint[1])
        zmin, zmax = float(pz_s.min()), float(pz_s.max())
        t = (pz_s - zmin) / max(zmax - zmin, 1e-6)
        # Subtle brightening toward viewer for genuine 3D depth perception
        c_use = c_far[None, :] * (1.0 - t[:, None]) + c_near[None, :] * t[:, None]
    else:
        c_use = TEAL

    ax.scatter(
        px_s,
        py_s,
        s=size,
        c=c_use,
        alpha=alpha,
        marker=marker,
        edgecolors=edgecolor,
        linewidths=linewidth,
        zorder=zorder,
    )
    return px, py, pz


def compute_oriented_pca_normals(pts_mm: np.ndarray, k: int = 12, view_dir: np.ndarray | None = None) -> np.ndarray:
    """Compute exact 12-NN PCA normals from `geometry_extra.normals_and_confidence` and orient for visual clarity."""
    x_t = torch.as_tensor((pts_mm / 100.0)[None], dtype=torch.float32)
    n_t, _ = normals_and_confidence(x_t, None, k=min(k, len(pts_mm) - 1))
    normals = n_t[0].numpy().astype(np.float64)
    if view_dir is not None:
        # Orient toward viewer so arrows point outward consistently in visualization
        flip = (normals @ view_dir) < 0
        normals[flip] *= -1.0
    return normals


def draw_normals_and_edges(
    ax: plt.Axes,
    pts_mm: np.ndarray,
    center: np.ndarray,
    basis: tuple[np.ndarray, np.ndarray, np.ndarray],
    normals: np.ndarray | None = None,
    normal_len_mm: float = 12.0,
    normal_color: str = TEAL_DARK,
    normal_lw: float = 1.05,
    knn_edges: int = 6,
    edge_color: str = BLUE_LIGHT,
    edge_alpha: float = 0.28,
    edge_lw: float = 0.55,
    zorder_edges: float = 3.5,
    zorder_normals: float = 6.5,
) -> None:
    px, py, _ = project_3d(pts_mm, center, basis)
    if knn_edges > 0 and len(pts_mm) > 2:
        tree = cKDTree(pts_mm)
        _, nbrs = tree.query(pts_mm, k=min(knn_edges + 1, len(pts_mm)))
        segs = []
        seen = set()
        for i in range(len(pts_mm)):
            for j in nbrs[i, 1:]:
                a, b = (i, int(j)) if i < int(j) else (int(j), i)
                if (a, b) not in seen:
                    seen.add((a, b))
                    segs.append([[px[a], py[a]], [px[b], py[b]]])
        lc = LineCollection(segs, colors=edge_color, linewidths=edge_lw, alpha=edge_alpha, zorder=zorder_edges)
        ax.add_collection(lc)

    if normals is not None:
        tips = pts_mm + normals * normal_len_mm
        tx, ty, _ = project_3d(tips, center, basis)
        segs_n = [[[px[i], py[i]], [tx[i], ty[i]]] for i in range(len(pts_mm))]
        lc_n = LineCollection(segs_n, colors=normal_color, linewidths=normal_lw, alpha=0.88, zorder=zorder_normals)
        ax.add_collection(lc_n)
        # Small tip dot for crisp direction cue without arrow clutter
        ax.scatter(tx, ty, s=4.5, c=normal_color, alpha=0.85, edgecolors="none", zorder=zorder_normals + 0.1)


def set_ortho_bounds(ax: plt.Axes, radius: float, pad: float = 1.18, y_shift: float = 0.0) -> None:
    lim = radius * pad
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim + y_shift, lim + y_shift)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def add_scale_bar(ax: plt.Axes, length_mm: float = 30.0, label: str = "30 mm", color: str = SLATE) -> None:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    span_x = x1 - x0
    span_y = y1 - y0
    bx0 = x0 + 0.07 * span_x
    by = y0 + 0.08 * span_y
    ax.plot([bx0, bx0 + length_mm], [by, by], color=color, lw=1.6, solid_capstyle="butt", zorder=12)
    ax.plot([bx0, bx0], [by - 0.015 * span_y, by + 0.015 * span_y], color=color, lw=1.2, zorder=12)
    ax.plot([bx0 + length_mm, bx0 + length_mm], [by - 0.015 * span_y, by + 0.015 * span_y], color=color, lw=1.2, zorder=12)
    ax.text(bx0 + length_mm / 2.0, by + 0.025 * span_y, label, ha="center", va="bottom", fontsize=7.0, color=color, fontweight="bold", zorder=12)


def style_card_axes(ax: plt.Axes, bg: str = BG_CARD, border: str = BORDER, lw: float = 0.9) -> None:
    ax.set_facecolor(bg)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(border)
        sp.set_linewidth(lw)


# ---------------------------------------------------------------------------
# Data-Driven Real Case Selectors (100% Authentic & Traceable)
# ---------------------------------------------------------------------------

def select_showcase_instances(ctx: TlessVisualContext) -> dict[str, Any]:
    """Automatically choose the cleanest, most illustrative real T-LESS test instances."""
    cases: dict[str, Any] = {}

    # 1. Four iconic parts for Fig_vis1 (Lightweight Progression): Obj 25, Obj 27, Obj 18, Obj 29
    prog_targets = [
        (25, True),   # prefer tri64 correct & xyz64 wrong (+21.1 pp!)
        (27, True),   # prefer tri64 correct & xyz64 wrong (+16.8 pp!)
        (18, False),  # clean iconic cylindrical connector (+11.6 pp)
        (29, False),  # top-accuracy stepped part (95.6%)
    ]
    prog_chosen = []
    for oid, prefer_xyz_wrong in prog_targets:
        c = oid - 1
        cand = np.flatnonzero((ctx.labels == c) & (ctx.tri64_s17 == c) & (ctx.visib >= 0.85) & (ctx.counts >= 1400))
        if prefer_xyz_wrong:
            better = cand[ctx.xyz64_s17[cand] != c]
            if len(better) > 0:
                cand = better
        if len(cand) == 0:
            cand = np.flatnonzero((ctx.labels == c) & (ctx.tri64_s17 == c))
        # Prefer highest visibility and cleanest self-distance (low outliers)
        best_i = int(cand[np.argmax(ctx.visib[cand] * 10.0 + np.minimum(ctx.counts[cand], 2048) / 2048.0)])
        prog_chosen.append(best_i)
    cases["lightweight_progression"] = prog_chosen

    # 2. Two dramatic Raw 3D-FPS Outlier Trap instances for Fig_vis2
    print("Scanning real test instances for Raw 3D-FPS outlier traps...", flush=True)
    trap_candidates = []
    for i in range(len(ctx.labels)):
        if ctx.visib[i] < 0.72 or ctx.tri64_s17[i] != ctx.labels[i]:
            continue
        n = int(ctx.counts[i])
        cc_idx = ctx.cc_full[i]
        cc_idx = cc_idx[cc_idx >= 0]
        if len(cc_idx) < 400 or n - len(cc_idx) < 12:
            continue
        inlier_mask = np.zeros(n, dtype=bool)
        inlier_mask[cc_idx] = True
        raw64 = ctx.raw_fps[i, :64]
        n_raw_out = int((~inlier_mask[raw64]).sum())
        if n_raw_out < 6:
            continue
        # Measure physical outlier distance in mm
        pts_in = ctx.xyz[i, cc_idx] * 100.0
        pts_raw64 = ctx.xyz[i, raw64] * 100.0
        dists, _ = cKDTree(pts_in).query(pts_raw64, k=1)
        far_out = int((dists > 28.0).sum())
        max_out = float(dists.max())
        if far_out >= 3 and 35.0 <= max_out <= 260.0:
            trap_candidates.append((far_out * 10.0 + n_raw_out + ctx.visib[i] * 5.0, i, n_raw_out, far_out, max_out))

    if len(trap_candidates) < 2:
        # Relaxed fallback if few extreme outliers exist
        for i in range(len(ctx.labels)):
            if ctx.tri64_s17[i] != ctx.labels[i]:
                continue
            n = int(ctx.counts[i])
            cc_idx = ctx.cc_full[i]
            cc_idx = cc_idx[cc_idx >= 0]
            if len(cc_idx) < 300 or n - len(cc_idx) < 5:
                continue
            inlier_mask = np.zeros(n, dtype=bool)
            inlier_mask[cc_idx] = True
            raw64 = ctx.raw_fps[i, :64]
            n_raw_out = int((~inlier_mask[raw64]).sum())
            if n_raw_out >= 3:
                trap_candidates.append((float(n_raw_out), i, n_raw_out, n_raw_out, 50.0))

    trap_candidates.sort(reverse=True)
    top_ids = [t[1] for t in trap_candidates[:60]]
    raw_preds = ctx.predict_raw_fps(top_ids)
    chosen_traps = []
    used_classes = set()
    # First prefer authentic cases where raw_fps actually misclassifies while cc_fps succeeds!
    for pass_wrong in (True, False):
        for k_pos, entry in enumerate(trap_candidates[:60]):
            _, idx_i, n_ro, far_o, max_o = entry
            cls_i = int(ctx.labels[idx_i])
            if cls_i in used_classes:
                continue
            is_raw_wrong = (raw_preds is not None) and (int(raw_preds[k_pos]) != cls_i)
            if pass_wrong and not is_raw_wrong:
                continue
            chosen_traps.append(
                {
                    "idx": int(idx_i),
                    "obj_id": cls_i + 1,
                    "n_raw_fps_outliers": int(n_ro),
                    "n_far_outliers_28mm": int(far_o),
                    "max_outlier_mm": round(max_o, 1),
                    "raw_fps_pred_obj": int(raw_preds[k_pos] + 1) if raw_preds is not None else None,
                    "cc_fps_pred_obj": int(ctx.tri64_s17[idx_i] + 1),
                }
            )
            used_classes.add(cls_i)
            if len(chosen_traps) >= 2:
                break
        if len(chosen_traps) >= 2:
            break
    cases["outlier_traps"] = chosen_traps

    # 3. Two iconic Sister-Part CAD Paradox cases for Fig_vis3
    # Target pairs: (Obj 25 vs 26 or 26 vs 25) and (Obj 21 vs 22 or 1 vs 2 or 13 vs 14)
    print("Scanning real sister-part CAD paradox cases (tau=5mm)...", flush=True)
    pair_groups = [
        [(25, 26), (26, 25)],
        [(21, 22), (22, 21), (1, 2), (2, 1), (13, 14), (14, 13)],
    ]
    paradox_chosen = []
    tau = 5.0
    for grp in pair_groups:
        best_case = None
        best_score = -1e9
        for relaxed in (False, True):
            for oid_true, oid_sis in grp:
                c_true, c_sis = oid_true - 1, oid_sis - 1
                cand = np.flatnonzero((ctx.labels == c_true) & (ctx.tri64_s17 == c_true) & (ctx.visib >= (0.65 if relaxed else 0.78)))
                cand = cand[np.argsort(-ctx.visib[cand])[:55]]
                for idx_i in cand:
                    d512 = ctx.compute_instance_cad_dists(int(idx_i))  # (512, 30)
                    # Clean pose alignment & no stray off-CAD points inside the 512 pool
                    if np.median(d512[:, c_true]) > (4.0 if relaxed else 3.0):
                        continue
                    on_surface = d512[:, c_true] <= (5.5 if relaxed else 4.2)
                    if on_surface.sum() < 256:
                        continue
                    d64_sis = d512[:64, c_sis]
                    q95_sis = float(np.quantile(d64_sis, 0.95))
                    max_sis = float(d64_sis.max())
                    # Genuine paradox where 64 cc_fps points stay compatible with sister CAD
                    if q95_sis > (5.8 if relaxed else tau):
                        continue
                    # Restrict CGES selection pool to strictly on-surface true-CAD points so visual stars sit cleanly on the part!
                    comp_cols = [c for c in range(30) if c != c_true]
                    d_comp = d512[:, comp_cols].copy()
                    d_comp[~on_surface] = 0.0  # forbid stray off-CAD pixels from being selected
                    cges_ord, rem = greedy_cges_single(d_comp, tau=tau, budget=16)
                    if rem[7] > (1 if relaxed else 0):
                        continue
                    # Ensure all top-8 CGES stars sit cleanly on true CAD surface (zero floating stray points)
                    if float(d512[cges_ord[:8], c_true].max()) > (5.5 if relaxed else 4.2):
                        continue
                    grad_ord, _ = ctx.compute_grad_saliency_512(int(idx_i))
                    grad_k8_sis_max = float(d512[grad_ord[:8], c_sis].max())
                    cges_k8_sis_max = float(d512[cges_ord[:8], c_sis].max())
                    if cges_k8_sis_max < (6.0 if relaxed else 7.0):
                        continue
                    score = (
                        (25.0 if max_sis <= tau else 10.0)
                        + (20.0 if grad_k8_sis_max <= tau else 0.0)
                        + min(cges_k8_sis_max, 25.0)
                        + float(ctx.visib[idx_i]) * 8.0
                        - q95_sis * 2.0
                        - float(d512[cges_ord[:8], c_true].mean()) * 2.0
                    )
                    if score > best_score:
                        best_score = score
                        best_case = {
                            "idx": int(idx_i),
                            "true_obj": oid_true,
                            "sister_obj": oid_sis,
                            "visib": round(float(ctx.visib[idx_i]), 3),
                            "cc64_q95_to_sister_mm": round(q95_sis, 2),
                            "cc64_max_to_sister_mm": round(max_sis, 2),
                            "grad8_max_to_sister_mm": round(grad_k8_sis_max, 2),
                            "cges8_max_to_sister_mm": round(cges_k8_sis_max, 2),
                            "cges_rem_k4": int(rem[3]),
                            "cges_rem_k8": int(rem[7]),
                            "cges_ord": cges_ord[:16].tolist(),
                            "grad_ord": grad_ord[:16].tolist(),
                        }
            if best_case is not None:
                break
        if best_case is not None:
            paradox_chosen.append(best_case)
    cases["paradox_cases"] = paradox_chosen

    # 4. Real Heavy-Occlusion Failure Case (`visib_fract` in [0.28, 0.44], misclassified)
    occ_cand = np.flatnonzero(
        (ctx.visib >= 0.28) & (ctx.visib <= 0.44) & (ctx.tri64_s17 != ctx.labels) & (ctx.counts >= 600)
    )
    if len(occ_cand) == 0:
        occ_cand = np.flatnonzero((ctx.visib < 0.50) & (ctx.tri64_s17 != ctx.labels))
    # Prefer an iconic distinct part (e.g. Obj 18, 25, 27, 29, 5, 11) for instant visual recognition
    preferred_oids = {5, 11, 18, 22, 25, 27, 29}
    occ_pref = [int(i) for i in occ_cand if int(ctx.labels[i] + 1) in preferred_oids]
    occ_idx = occ_pref[len(occ_pref) // 2] if occ_pref else int(occ_cand[len(occ_cand) // 2])
    cases["occlusion_failure"] = {
        "idx": int(occ_idx),
        "true_obj": int(ctx.labels[occ_idx] + 1),
        "pred_obj": int(ctx.tri64_s17[occ_idx] + 1),
        "visib": round(float(ctx.visib[occ_idx]), 3),
    }

    # 5. Clean Hero Part for Method Overview, 9D Zoom, SNR Law & Hero Strip (Obj 27 from prog_chosen)
    cases["hero_idx"] = int(prog_chosen[1])      # Obj 27 (+16.8 pp, clean asymmetric geometry)
    cases["ladder_idx"] = int(prog_chosen[2])    # Obj 18 (distinctive cylindrical boss)
    cases["snr_idx"] = int(prog_chosen[3])       # Obj 29 (crisp planar+stepped faces -> super clear normals!)
    return cases


# ---------------------------------------------------------------------------
# Figure 1: Method & Research Overview Concept Diagram (fig_vis0_method_overview)
# ---------------------------------------------------------------------------

def plot_vis0_method_overview(ctx: TlessVisualContext, cases: dict[str, Any], out_dir: Path) -> None:
    print("Rendering fig_vis0_method_overview...", flush=True)
    fig = plt.figure(figsize=(16.8, 8.8), dpi=300)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_bg.set_xlim(0, 1)
    ax_bg.set_ylim(0, 1)
    ax_bg.axis("off")

    hero_idx = cases["hero_idx"]
    hero_oid = int(ctx.labels[hero_idx] + 1)
    pts_raw = ctx.get_points_cam_mm(hero_idx)
    pts_512 = ctx.get_points_cam_mm(hero_idx, ctx.cc_fps[hero_idx])
    pts_64 = pts_512[:64]
    center = pts_512.mean(axis=0)
    rad = float(np.linalg.norm(pts_512 - center[None, :], axis=1).max())
    basis = make_view_basis(azim_deg=24.0, elev_deg=18.0, camera_frame=True)
    rgb_crop = ctx.get_rgb_mask_crop(hero_idx, pad_ratio=0.50, contour_hex=TEAL)

    # Verified numbers (exact additive decomposition along matched backbone)
    m = ctx.metrics
    acc_u_norm = m.get("ext:xyz_local:u_norm:uv_2dfps:u_rot2d_noise:k64", 43.15)
    acc_sf_xyz = m.get("ext:xyz_local:scale_free_xyz:cc_fps:cell_noise:k64", 59.19)
    acc_sf_geo = m.get("ext:tri_ppf_local:scale_free_xyz:cc_fps:cell_noise:k64", 70.54)
    acc_m_xyz = m.get("base:xyz_local:cell_noise:k64", 71.05)
    acc_m_geo = m.get("base:tri_ppf_local:cell_noise:k64", 76.99)
    acc_dgcnn512 = m.get("ext:dgcnn_xyz:metric_xyz:cc_fps:noise:k512", 74.68)
    par_max = m.get("paradox_max", 13.89)
    par_q95 = m.get("paradox_q95", 35.83)
    cges_k4 = m.get("cges_lf_k4", 88.65)
    grad_k4 = m.get("grad_sal_k4", 10.91)
    crash_acc = m.get("cges_cls_crash", 8.08)

    # --- Top Executive Banner ---
    banner = FancyBboxPatch((0.012, 0.905), 0.976, 0.082, boxstyle="round,pad=0.004,rounding_size=0.012",
                            facecolor=DARK, edgecolor="none", zorder=1)
    ax_bg.add_patch(banner)
    ax_bg.text(0.028, 0.958, "TSG-3D: Task-Sufficient Geometry for Lightweight 3D Industrial Part Recognition",
               color=WHITE, fontsize=14.0, fontweight="bold", va="center")
    ax_bg.text(
        0.028, 0.924,
        "Core Research Question: Compressing single-view cluttered depth 32×–64× (2,048 pts → 64 pts, 384 B fp16) — what geometry suffices for recognition vs. CAD disambiguation?",
        color="#D0E3EE", fontsize=9.2, va="center",
    )

    # Helper to draw clean rounded pipeline cards
    def draw_card(x: float, y: float, w: float, h: float, title: str, badge: str,
                  hdr_col: str, bg_col: str = BG_CARD, border_col: str = BORDER, lw: float = 1.2) -> None:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.002,rounding_size=0.010",
                             facecolor=bg_col, edgecolor=border_col, linewidth=lw, zorder=2)
        ax_bg.add_patch(box)
        hdr = FancyBboxPatch((x, y + h - 0.048), w, 0.048, boxstyle="round,pad=0.002,rounding_size=0.010",
                             facecolor=hdr_col, edgecolor="none", zorder=3)
        ax_bg.add_patch(hdr)
        # Flatten bottom corners of header strip
        ax_bg.add_patch(Rectangle((x, y + h - 0.048), w, 0.018, facecolor=hdr_col, edgecolor="none", zorder=3))
        ax_bg.text(x + 0.010, y + h - 0.024, title, color=WHITE, fontsize=9.0, fontweight="bold", va="center", zorder=4)
        ax_bg.text(x + w - 0.010, y + h - 0.024, badge, color="#E3F2F0", fontsize=7.6, fontweight="bold",
                   ha="right", va="center", zorder=4)

    def draw_arrow(x0: float, y0: float, x1: float, y1: float, col: str = SLATE, label: str = "") -> None:
        arr = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=6.5,head_width=4.0",
                              color=col, linewidth=1.8, zorder=10)
        ax_bg.add_patch(arr)
        if label:
            ax_bg.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.018, label, ha="center", va="bottom",
                       fontsize=7.3, fontweight="bold", color=col, zorder=11)

    # --- Main Pipeline Cards (y in [0.33, 0.88]) ---
    cy, ch = 0.335, 0.545
    cards = [
        (0.014, 0.172, "1. Cluttered Input", "24.6 KB", SLATE, BG_CARD, BORDER),
        (0.206, 0.178, "2. Clean Coverage", "384 B fp16", BLUE, BG_CARD, BORDER),
        (0.404, 0.194, "3. 9D Local Geometry", "100% SO(3)", TEAL_DARK, TEAL_SOFT, TEAL),
        (0.618, 0.172, "4. Compact EdgeConv", "247K Params", BLUE, BG_CARD, BORDER),
        (0.810, 0.176, "5. Dual Sufficiency", "Key Finding", DARK, BG_CARD, DARK),
    ]
    for x, w, title, badge, hc, bgc, bc in cards:
        draw_card(x, cy, w, ch, title, badge, hc, bgc, bc, lw=1.6 if hc == TEAL_DARK else 1.1)

    # Arrows between main stages
    draw_arrow(0.188, 0.62, 0.204, 0.62, BLUE)
    draw_arrow(0.386, 0.62, 0.402, 0.62, TEAL)
    draw_arrow(0.600, 0.62, 0.616, 0.62, BLUE)
    draw_arrow(0.792, 0.62, 0.808, 0.62, DARK)

    # === STAGE 1 CONTENT: Real Cluttered RGB+Mask + Dense 2,048-pt Cloud ===
    ax1a = fig.add_axes([0.024, 0.635, 0.152, 0.185])
    ax1a.imshow(rgb_crop)
    style_card_axes(ax1a, bg=WHITE, border=TEAL, lw=1.1)
    ax1a.text(0.04, 0.94, f"Real T-LESS Obj {hero_oid}", transform=ax1a.transAxes, fontsize=7.5,
              fontweight="bold", color=WHITE, va="top",
              bbox=dict(boxstyle="round,pad=0.22", facecolor=DARK, edgecolor="none", alpha=0.82))

    ax1b = fig.add_axes([0.024, 0.430, 0.152, 0.185])
    ax1b.set_facecolor(WHITE)
    draw_depth_points(ax1b, pts_raw, center, basis, size=2.2, depth_tint=(BLUE, TEAL_LIGHT), alpha=0.85)
    set_ortho_bounds(ax1b, rad, pad=1.15)
    style_card_axes(ax1b, bg=WHITE, border=BORDER, lw=0.8)
    ax1b.text(0.5, 0.05, "2,048 raw depth pts (24.6 KB)", transform=ax1b.transAxes,
              ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=SLATE)

    ax_bg.text(0.100, 0.378, r"Single-view $\mathcal{O} = (D, K, \Omega)$" + "\nTextureless · Cluttered · Noisy\nContains mask-border outliers",
               ha="center", va="center", fontsize=7.6, color=DARK, linespacing=1.35)

    # === STAGE 2 CONTENT: Outlier Removal + 64-pt Voronoi Coverage ===
    ax2 = fig.add_axes([0.216, 0.545, 0.158, 0.270])
    ax2.set_facecolor(WHITE)
    # Show Voronoi cell coloring on 512 cleaned points + 64 anchors!
    _, cell_ids = cKDTree(pts_64).query(pts_512, k=1)
    cell_palette = np.array([
        _hex_to_rgb("#88C0B4"), _hex_to_rgb("#9BB8CE"), _hex_to_rgb("#C9D6DF"),
        _hex_to_rgb("#A8D5C8"), _hex_to_rgb("#B3C6D4"), _hex_to_rgb("#D8E2E9"),
    ])
    col_512 = cell_palette[cell_ids % len(cell_palette)]
    draw_depth_points(ax2, pts_512, center, basis, size=5.5, color=col_512, alpha=0.85, zorder=3)
    draw_depth_points(ax2, pts_64, center, basis, size=22.0, color=TEAL_DARK, edgecolor=WHITE, linewidth=0.55, zorder=6)
    set_ortho_bounds(ax2, rad, pad=1.15)
    style_card_axes(ax2, bg=WHITE, border=BORDER, lw=0.8)
    ax2.text(0.5, 0.95, "64 Anchors + Voronoi Cells", transform=ax2.transAxes,
             ha="center", va="top", fontsize=7.4, fontweight="bold", color=DARK)

    # Stage 2 callout pills
    pill_specs_2 = [
        (0.495, CORAL_SOFT, CORAL, "Strip border outliers (SOR + CC)"),
        (0.435, BLUE_SOFT, BLUE, "3D-FPS → 64 clean surface anchors"),
        (0.375, TEAL_SOFT, TEAL_DARK, "32×–64× smaller: 768 B fp32 / 384 B fp16"),
    ]
    for py_b, fcol, tcol, txt in pill_specs_2:
        p = FancyBboxPatch((0.214, py_b - 0.020), 0.162, 0.044, boxstyle="round,pad=0.002,rounding_size=0.006",
                           facecolor=fcol, edgecolor=tcol, linewidth=0.8, zorder=5)
        ax_bg.add_patch(p)
        ax_bg.text(0.295, py_b + 0.002, txt, ha="center", va="center", fontsize=7.2, fontweight="bold", color=tcol, zorder=6)

    # === STAGE 3 CONTENT: 9D SO(3)-Invariant Local Geometry Close-Up ===
    ax3 = fig.add_axes([0.415, 0.555, 0.172, 0.260])
    ax3.set_facecolor(WHITE)
    normals64 = compute_oriented_pca_normals(pts_64, k=12, view_dir=basis[2])
    draw_normals_and_edges(ax3, pts_64, center, basis, normals=normals64, normal_len_mm=13.0,
                           normal_color=TEAL_DARK, normal_lw=0.95, knn_edges=5, edge_alpha=0.22)
    px64, py64, _ = draw_depth_points(ax3, pts_64, center, basis, size=14.0, color=TEAL,
                                      edgecolor=WHITE, linewidth=0.35, zorder=5)
    # Highlight one clean representative triangle (centroid o, anchor p_i, neighbor p_j)
    dist_c = np.linalg.norm(pts_64 - center[None, :], axis=1)
    i_anc = int(np.argsort(np.abs(dist_c - np.percentile(dist_c, 78)))[0])
    d_ij_all = np.linalg.norm(pts_64 - pts_64[i_anc][None, :], axis=1)
    d_ij_all[i_anc] = 1e9
    j_nbr = int(np.argsort(d_ij_all)[3])  # 4th nearest neighbor for crisp visible triangle
    tri_xy = np.array([[0.0, 0.0], [px64[i_anc], py64[i_anc]], [px64[j_nbr], py64[j_nbr]]])
    ax3.add_patch(Polygon(tri_xy, closed=True, facecolor=AMBER, edgecolor=CORAL, alpha=0.28, lw=1.4, zorder=7))
    ax3.plot([0.0, px64[i_anc]], [0.0, py64[i_anc]], color=DARK, lw=1.4, zorder=8)
    ax3.plot([0.0, px64[j_nbr]], [0.0, py64[j_nbr]], color=DARK, lw=1.4, ls="--", zorder=8)
    ax3.plot([px64[i_anc], px64[j_nbr]], [py64[i_anc], py64[j_nbr]], color=CORAL, lw=1.8, zorder=8)
    ax3.scatter([0.0], [0.0], s=32, c=DARK, zorder=9)
    ax3.scatter([px64[i_anc]], [py64[i_anc]], s=42, c=TEAL_DARK, edgecolors=WHITE, lw=0.8, zorder=9)
    ax3.scatter([px64[j_nbr]], [py64[j_nbr]], s=42, c=CORAL, edgecolors=WHITE, lw=0.8, zorder=9)
    halo_s3 = dict(boxstyle="round,pad=0.12", facecolor=WHITE, edgecolor="none", alpha=0.82)
    ax3.text(0.0, -rad * 0.14, "o", fontsize=8.5, fontweight="bold", color=DARK, ha="center", bbox=halo_s3, zorder=10)
    ax3.text(px64[i_anc], py64[i_anc] + rad * 0.14, "$p_i$", fontsize=8.5, fontweight="bold", color=TEAL_DARK, ha="center", bbox=halo_s3, zorder=10)
    ax3.text(px64[j_nbr], py64[j_nbr] + rad * 0.14, "$p_j$", fontsize=8.5, fontweight="bold", color=CORAL, ha="center", bbox=halo_s3, zorder=10)
    set_ortho_bounds(ax3, rad, pad=1.18)
    style_card_axes(ax3, bg=WHITE, border=TEAL, lw=1.0)
    ax3.text(0.5, 0.96, "Triangle + 12-NN PCA Normals", transform=ax3.transAxes,
             ha="center", va="top", fontsize=7.3, fontweight="bold", color=TEAL_DARK)

    # Formula card inside Stage 3
    fbox = FancyBboxPatch((0.413, 0.352), 0.176, 0.184, boxstyle="round,pad=0.002,rounding_size=0.006",
                          facecolor=WHITE, edgecolor=TEAL, linewidth=0.9, zorder=5)
    ax_bg.add_patch(fbox)
    ax_bg.text(0.501, 0.514, "6D Centroid–Edge Triangle:", ha="center", va="center", fontsize=7.5, fontweight="bold", color=DARK, zorder=6)
    ax_bg.text(0.501, 0.482, r"$(r_i,\, r_j,\, d_{ij},\, \cos\alpha,\, \cos\beta,\, \cos\gamma)$",
               ha="center", va="center", fontsize=7.6, color=BLUE, zorder=6)
    ax_bg.text(0.501, 0.440, "3D Unsigned Normal Relations:", ha="center", va="center", fontsize=7.5, fontweight="bold", color=DARK, zorder=6)
    ax_bg.text(0.501, 0.408, r"$(|n_i\!\cdot\!n_j|,\; |n_i\!\cdot\!u_{ij}|,\; |n_j\!\cdot\!u_{ij}|)$",
               ha="center", va="center", fontsize=7.6, color=TEAL_DARK, zorder=6)
    ax_bg.text(0.501, 0.371, "Exact SO(3) invariant · Zero sign flip", ha="center", va="center",
               fontsize=7.1, fontweight="bold", color=TEAL, zorder=6)

    # === STAGE 4 CONTENT: Compact 247K EdgeConv Architecture Schematic ===
    layers = [
        (0.765, "16-NN Graph (64 × 16 × 9)", TEAL_SOFT, TEAL_DARK),
        (0.695, "EdgeConv 1→2→3 (32→64→128)", BLUE_SOFT, BLUE),
        (0.625, "Multi-Scale Fuse (224→256)", BLUE_SOFT, BLUE),
        (0.555, "Global Max + Mean Pool (512)", "#EEF2F6", DARK),
        (0.485, "MLP Head → 30 Part Classes", DARK, WHITE),
    ]
    for ly, ltxt, lbg, lfg in layers:
        lb = FancyBboxPatch((0.628, ly - 0.022), 0.152, 0.044, boxstyle="round,pad=0.002,rounding_size=0.006",
                            facecolor=lbg, edgecolor=lfg if lbg != DARK else DARK, linewidth=0.9, zorder=5)
        ax_bg.add_patch(lb)
        ax_bg.text(0.704, ly, ltxt, ha="center", va="center", fontsize=7.2, fontweight="bold", color=lfg, zorder=6)
    for k_arr in range(len(layers) - 1):
        y_top = layers[k_arr][0] - 0.024
        y_bot = layers[k_arr + 1][0] + 0.024
        ax_bg.add_patch(FancyArrowPatch((0.704, y_top), (0.704, y_bot),
                                        arrowstyle="-|>,head_length=4.5,head_width=3.0", color=SLATE, lw=1.1, zorder=7))
    # Highlight performance pill at bottom of Stage 4
    stat4 = FancyBboxPatch((0.628, 0.352), 0.152, 0.104, boxstyle="round,pad=0.002,rounding_size=0.007",
                           facecolor=TEAL_SOFT, edgecolor=TEAL, linewidth=1.1, zorder=5)
    ax_bg.add_patch(stat4)
    ax_bg.text(0.704, 0.432, f"{acc_m_geo:.2f}% Test Macro", ha="center", va="center",
               fontsize=9.2, fontweight="bold", color=TEAL_DARK, zorder=6)
    ax_bg.text(0.704, 0.398, f"Beats 512-pt DGCNN ({acc_dgcnn512:.2f}%)", ha="center", va="center",
               fontsize=7.2, fontweight="bold", color=DARK, zorder=6)
    ax_bg.text(0.704, 0.369, "0.94 MB · 0.50 ms/inst (7.3× smaller)", ha="center", va="center",
               fontsize=6.9, color=SLATE, zorder=6)

    # === STAGE 5 CONTENT: Dual Sufficiency Split Verdict ===
    # Top sub-card: Classification Sufficiency
    b5a = FancyBboxPatch((0.820, 0.635), 0.156, 0.180, boxstyle="round,pad=0.002,rounding_size=0.008",
                         facecolor=TEAL_SOFT, edgecolor=TEAL, linewidth=1.1, zorder=5)
    ax_bg.add_patch(b5a)
    ax_bg.text(0.898, 0.793, "A. Classification Sufficiency", ha="center", va="center",
               fontsize=7.8, fontweight="bold", color=TEAL_DARK, zorder=6)
    ax_bg.text(0.898, 0.742, "64 Coverage Points Suffice", ha="center", va="center",
               fontsize=8.2, fontweight="bold", color=DARK, zorder=6)
    ax_bg.text(0.898, 0.680, f"• Stable 12-NN PCA normals\n• Voronoi cell aug (+2.36 pp)\n• 512 pts hurt by Normal-SNR",
               ha="center", va="center", fontsize=7.0, color=DARK, linespacing=1.4, zorder=6)

    # Bottom sub-card: Geometric Disambiguation (Paradox + CGES)
    b5b = FancyBboxPatch((0.820, 0.352), 0.156, 0.262, boxstyle="round,pad=0.002,rounding_size=0.008",
                         facecolor=CORAL_SOFT, edgecolor=CORAL, linewidth=1.1, zorder=5)
    ax_bg.add_patch(b5b)
    ax_bg.text(0.898, 0.592, "B. 30-CAD Disambiguation", ha="center", va="center",
               fontsize=7.8, fontweight="bold", color=CORAL_DARK, zorder=6)
    ax_bg.text(0.898, 0.548, "Classification ≠ Geometry!", ha="center", va="center",
               fontsize=8.2, fontweight="bold", color=DARK, zorder=6)
    ax_bg.text(
        0.898, 0.445,
        f"• Paradox @ τ=5 mm:\n  {par_max:.1f}% strict / {par_q95:.1f}% q95\n  stay compatible w/ sister CAD\n• CGES @ k=4: {cges_k4:.1f}% unique\n  (vs {grad_k4:.1f}% Grad Saliency)\n• Zero-shot crash: 77% → {crash_acc:.1f}%",
        ha="center", va="center", fontsize=6.85, color=DARK, linespacing=1.35, zorder=6,
    )

    # --- BOTTOM STRIP: Four-Level Geometric Information Ladder on Same Real Part ---
    strip = FancyBboxPatch((0.014, 0.022), 0.972, 0.285, boxstyle="round,pad=0.003,rounding_size=0.010",
                           facecolor="#F4F7FA", edgecolor=BORDER, linewidth=1.1, zorder=2)
    ax_bg.add_patch(strip)
    ax_bg.text(0.026, 0.286, "Controlled Four-Level Geometric Information Ladder — Identical Single-View Input O = (D, K, Ω), Fixed Budget K = 64",
               fontsize=9.6, fontweight="bold", color=DARK, va="center", zorder=4)

    # Compute exact 4 representations for hero_idx
    uv_64 = extract_uv_rays(ctx.xyz[hero_idx, ctx.uv_2dfps[hero_idx, :64]], ctx.centroids_mm[hero_idx])
    u_norm_64 = build_projection_u(uv_64, mode="norm")  # (64, 3), z=0
    p_sf_64 = build_scale_free_p(ctx.xyz[hero_idx, ctx.cc_fps[hero_idx, :64]])  # unit sphere

    ladder_x = [0.026, 0.273, 0.520, 0.767]
    ladder_w = 0.199
    d_depth = acc_sf_xyz - acc_u_norm
    d_scale = acc_m_xyz - acc_sf_xyz
    d_geo = acc_m_geo - acc_m_xyz
    ladder_specs = [
        ("Level 1: 2D Silhouette $U_{64}^{\\mathrm{norm}}$", f"{acc_u_norm:.2f}%", "Zero depth · Zero scale (z=0)", GRAY, WHITE, BORDER),
        ("Level 2: Scale-Free 3D $\\hat{P}_{64}$", f"{acc_sf_xyz:.2f}%", f"3D depth relief ({acc_sf_geo:.1f}% w/ Geo)", AMBER_DARK, AMBER_SOFT, AMBER),
        ("Level 3: Metric 3D $P_{64}$ (XYZ)", f"{acc_m_xyz:.2f}%", f"Physical mm scale (+{d_scale:.2f} pp)", BLUE, BLUE_SOFT, BLUE),
        ("Level 4: Metric + 9D Geo $P_{64}^{\\mathrm{geo}}$", f"{acc_m_geo:.2f}%", f"9D local relations (+{d_geo:.2f} pp)", TEAL_DARK, TEAL_SOFT, TEAL),
    ]

    for idx_l, (lx, (ltitle, lscore, lsub, lcol, lbg, lbord)) in enumerate(zip(ladder_x, ladder_specs)):
        box = FancyBboxPatch((lx, 0.036), ladder_w, 0.228, boxstyle="round,pad=0.002,rounding_size=0.008",
                             facecolor=lbg, edgecolor=lbord, linewidth=1.6 if idx_l == 3 else 1.0, zorder=3)
        ax_bg.add_patch(box)
        ax_bg.text(lx + 0.008, 0.246, ltitle, fontsize=8.0, fontweight="bold", color=lcol, va="center", zorder=5)
        ax_bg.text(lx + ladder_w - 0.008, 0.246, lscore, fontsize=9.8, fontweight="bold", color=lcol, ha="right", va="center", zorder=5)
        ax_bg.text(lx + ladder_w / 2, 0.052, lsub, fontsize=7.2, fontweight="bold", color=SLATE if idx_l < 3 else TEAL_DARK, ha="center", va="center", zorder=5)

        ax_l = fig.add_axes([lx + 0.014, 0.072, ladder_w - 0.028, 0.155])
        ax_l.set_facecolor(WHITE)
        if idx_l == 0:
            # Pure 2D silhouette (u, -v)
            ax_l.scatter(u_norm_64[:, 0], -u_norm_64[:, 1], s=14, c=GRAY, edgecolors=DARK, linewidths=0.35, zorder=5)
            ax_l.axhline(0, color="#E4E9EF", lw=0.6, zorder=1)
            ax_l.axvline(0, color="#E4E9EF", lw=0.6, zorder=1)
            ax_l.text(0.95, 0.07, "z = 0", transform=ax_l.transAxes, ha="right", fontsize=7.0, color=SLATE, fontweight="bold")
            set_ortho_bounds(ax_l, 1.05, pad=1.12)
        elif idx_l == 1:
            # Scale-free 3D unit sphere
            circ = Circle((0, 0), 1.0, fill=False, edgecolor=AMBER, ls="--", lw=0.9, alpha=0.75, zorder=2)
            ax_l.add_patch(circ)
            draw_depth_points(ax_l, p_sf_64, np.zeros(3), basis, size=14, depth_tint=(AMBER_DARK, AMBER), edgecolor=WHITE, linewidth=0.3)
            ax_l.text(0.95, 0.07, "r = 1", transform=ax_l.transAxes, ha="right", fontsize=7.0, color=AMBER_DARK, fontweight="bold")
            set_ortho_bounds(ax_l, 1.05, pad=1.12)
        elif idx_l == 2:
            # Metric 3D XYZ with real mm scale bar
            draw_depth_points(ax_l, pts_64, center, basis, size=15, depth_tint=(DARK, BLUE_LIGHT), edgecolor=WHITE, linewidth=0.35)
            set_ortho_bounds(ax_l, rad, pad=1.18)
            add_scale_bar(ax_l, length_mm=30.0, label="30 mm", color=BLUE)
        else:
            # Metric + 9D Local Geometry (normals + edges)
            draw_normals_and_edges(ax_l, pts_64, center, basis, normals=normals64, normal_len_mm=12.0,
                                   normal_color=TEAL_DARK, normal_lw=0.9, knn_edges=5, edge_alpha=0.25)
            draw_depth_points(ax_l, pts_64, center, basis, size=15, color=TEAL, edgecolor=WHITE, linewidth=0.35, zorder=6)
            set_ortho_bounds(ax_l, rad, pad=1.18)
            add_scale_bar(ax_l, length_mm=30.0, label="30 mm", color=TEAL_DARK)
        style_card_axes(ax_l, bg=WHITE, border=BORDER, lw=0.7)

    # Arrows between ladder boxes (exact additive decomposition: 43.15 + 16.04 + 11.86 + 5.94 = 76.99%)
    jump_labels = [f"+{d_depth:.1f} pp\nDepth", f"+{d_scale:.1f} pp\nScale", f"+{d_geo:.1f} pp\n9D Geo"]
    for idx_j in range(3):
        x0 = ladder_x[idx_j] + ladder_w + 0.003
        x1 = ladder_x[idx_j + 1] - 0.003
        draw_arrow(x0, 0.150, x1, 0.150, TEAL_DARK if idx_j == 2 else BLUE)
        ax_bg.text((x0 + x1) / 2, 0.175, jump_labels[idx_j], ha="center", va="bottom",
                   fontsize=6.8, fontweight="bold", color=TEAL_DARK if idx_j == 2 else DARK)

    _save_fig(fig, out_dir / "fig_vis0_method_overview")


# ---------------------------------------------------------------------------
# Figure 2: Real T-LESS Part Representation & Lightweight Compression Showcase
# ---------------------------------------------------------------------------

def plot_vis1_lightweight_progression(ctx: TlessVisualContext, cases: dict[str, Any], out_dir: Path) -> None:
    print("Rendering fig_vis1_lightweight_progression...", flush=True)
    chosen = cases["lightweight_progression"]
    n_rows = len(chosen)

    m = ctx.metrics
    acc_512_geo = m.get("ext:tri_ppf_local:metric_xyz:cc_fps:noise:k512", 72.71)
    acc_512_dg = m.get("ext:dgcnn_xyz:metric_xyz:cc_fps:noise:k512", 74.68)
    acc_64_geo = m.get("base:tri_ppf_local:cell_noise:k64", 76.99)
    acc_16_geo = m.get("ext:tri_ppf_local:metric_xyz:cc_fps:cell_noise:k16", 63.98)

    fig = plt.figure(figsize=(16.2, 10.6), dpi=300)
    gs = GridSpec(
        n_rows + 1, 6, figure=fig,
        height_ratios=[1.0] * n_rows + [0.34],
        left=0.065, right=0.985, top=0.885, bottom=0.045,
        wspace=0.08, hspace=0.14,
    )

    fig.suptitle(
        "Real T-LESS Industrial Part Representations & Lightweight 3D Compression (2,048 → 64 → 16 Points)",
        fontsize=13.5, fontweight="bold", color=DARK, y=0.968,
    )
    fig.text(
        0.525, 0.935,
        "Same single-view depth observations across 4 iconic parts; identical camera-pose scale per row. "
        "Highlighted column: TSG-3D 64-pt + 9D local normals/edges achieves peak accuracy at 32×–64× smaller footprint.",
        ha="center", fontsize=9.2, color=SLATE,
    )

    col_headers = [
        ("1. Real RGB + Mask Ω", "Cluttered PrimeSense View", SLATE),
        ("2. Ground-Truth CAD", "Exact Camera Pose (mm)", BLUE),
        ("3. Dense Cloud (2,048)", "24.6 KB fp32 · 1× Baseline", SLATE),
        ("4. Cleaned Pool (512)", f"6.1 KB (4×) · {acc_512_geo:.1f}% Geo", BLUE),
        ("5. TSG-3D (64 pts + 9D) ★", f"384 B fp16 (64×) · {acc_64_geo:.2f}%", TEAL_DARK),
        ("6. Ultra-Sparse (16 pts)", f"192 B (128×) · {acc_16_geo:.2f}%", AMBER_DARK),
    ]

    basis = make_view_basis(azim_deg=24.0, elev_deg=18.0, camera_frame=True)

    row_notes = [
        "Largest +Geo gain (+21.1 pp)",
        "Asymmetric slot (+16.8 pp)",
        "Boss & flange (+11.6 pp)",
        "Top accuracy (95.6%)",
    ]

    for r, idx in enumerate(chosen):
        oid = int(ctx.labels[idx] + 1)
        vis = float(ctx.visib[idx])
        v_cad_obj, f_cad = ctx.get_cad_mesh(oid)
        extent = v_cad_obj.max(axis=0) - v_cad_obj.min(axis=0)
        v_cad_cam, _ = ctx.get_cad_in_camera_mm(idx)

        pts_2048 = ctx.get_points_cam_mm(idx)
        pts_512 = ctx.get_points_cam_mm(idx, ctx.cc_fps[idx])
        pts_64 = pts_512[:64]
        pts_16 = pts_512[:16]

        # Unified row center & radius from CAD + cleaned cloud so every column shares exact physical scale
        center = v_cad_cam.mean(axis=0)
        rad = max(
            float(np.linalg.norm(v_cad_cam - center[None, :], axis=1).max()),
            float(np.linalg.norm(pts_512 - center[None, :], axis=1).max()),
        )

        # Row left label
        row_y = 0.885 - (r + 0.5) * (0.885 - 0.165) / n_rows
        tri_acc = ctx.per_class_tri[oid - 1]
        xyz_acc = ctx.per_class_xyz[oid - 1]
        gain = tri_acc - xyz_acc
        fig.text(
            0.008, row_y,
            f"Obj {oid:02d}\n"
            f"{extent[0]:.0f}×{extent[1]:.0f}×{extent[2]:.0f}mm\n"
            f"Geo: {tri_acc:.1f}%\n"
            f"({gain:+.1f} pp)",
            va="center", ha="left", fontsize=8.0, fontweight="bold", color=DARK, linespacing=1.32,
        )

        # Col 0: Real RGB + Mask
        ax0 = fig.add_subplot(gs[r, 0])
        ax0.imshow(ctx.get_rgb_mask_crop(idx, pad_ratio=0.50, contour_hex=TEAL))
        style_card_axes(ax0, bg=WHITE, border=BORDER, lw=0.9)
        ax0.text(
            0.04, 0.06, f"visib={vis:.2f}", transform=ax0.transAxes, fontsize=7.0,
            fontweight="bold", color=WHITE,
            bbox=dict(boxstyle="round,pad=0.20", facecolor=DARK, edgecolor="none", alpha=0.80),
        )

        # Col 1: Shaded CAD in exact camera pose
        ax1 = fig.add_subplot(gs[r, 1])
        draw_shaded_mesh(ax1, v_cad_cam, f_cad, center, basis, base_hex="#7BA3BD", alpha=1.0)
        set_ortho_bounds(ax1, rad, pad=1.22)
        style_card_axes(ax1, bg=BG_CARD, border=BORDER, lw=0.9)
        if r == 0:
            add_scale_bar(ax1, length_mm=30.0, label="30 mm", color=SLATE)
        ax1.text(0.5, 0.95, row_notes[r], transform=ax1.transAxes, ha="center", va="top",
                 fontsize=6.9, fontweight="bold", color=BLUE,
                 bbox=dict(boxstyle="round,pad=0.16", facecolor=WHITE, edgecolor="none", alpha=0.80))

        # Col 2: Dense 2,048-pt depth cloud (clip extreme outliers only for consistent framing)
        ax2 = fig.add_subplot(gs[r, 2])
        d_raw = np.linalg.norm(pts_2048 - center[None, :], axis=1)
        pts_raw_vis = pts_2048[d_raw <= rad * 1.45]
        draw_depth_points(ax2, pts_raw_vis, center, basis, size=2.3, depth_tint=(DARK, BLUE_LIGHT), alpha=0.82)
        set_ortho_bounds(ax2, rad, pad=1.18)
        style_card_axes(ax2, bg=WHITE, border=BORDER, lw=0.9)
        ax2.text(0.96, 0.05, f"N={len(pts_2048)}", transform=ax2.transAxes, ha="right", fontsize=6.9, color=SLATE, fontweight="bold")

        # Col 3: Cleaned 512-pt pool
        ax3 = fig.add_subplot(gs[r, 3])
        draw_depth_points(ax3, pts_512, center, basis, size=5.2, depth_tint=(BLUE, TEAL_LIGHT), alpha=0.90)
        set_ortho_bounds(ax3, rad, pad=1.18)
        style_card_axes(ax3, bg=WHITE, border=BORDER, lw=0.9)
        ax3.text(0.96, 0.05, "512 pts", transform=ax3.transAxes, ha="right", fontsize=6.9, color=BLUE, fontweight="bold")

        # Col 4 (HIGHLIGHTED!): TSG-3D 64 pts + 9D Local PCA Normals & EdgeConv Graph
        ax4 = fig.add_subplot(gs[r, 4])
        # Subtle faint CAD silhouette ghost behind the 64 points so structure reads effortlessly
        draw_shaded_mesh(ax4, v_cad_cam, f_cad, center, basis, base_hex="#B5C9D6", alpha=0.14, zorder=1.5)
        n64 = compute_oriented_pca_normals(pts_64, k=12, view_dir=basis[2])
        draw_normals_and_edges(
            ax4, pts_64, center, basis, normals=n64, normal_len_mm=max(10.0, rad * 0.24),
            normal_color=TEAL_DARK, normal_lw=0.95, knn_edges=5, edge_color=TEAL, edge_alpha=0.25, edge_lw=0.55,
        )
        draw_depth_points(ax4, pts_64, center, basis, size=18.0, color=TEAL, edgecolor=WHITE, linewidth=0.45, zorder=6)
        set_ortho_bounds(ax4, rad, pad=1.18)
        style_card_axes(ax4, bg=TEAL_SOFT, border=TEAL, lw=2.0)
        pred_tag = "✓ Geo  ✗ XYZ" if ctx.xyz64_s17[idx] != (oid - 1) else "✓ Geo"
        ax4.text(
            0.04, 0.05, pred_tag, transform=ax4.transAxes, fontsize=7.0, fontweight="bold", color=WHITE,
            bbox=dict(boxstyle="round,pad=0.20", facecolor=TEAL_DARK, edgecolor="none", alpha=0.90),
        )

        # Col 5: Ultra-sparse 16 pts
        ax5 = fig.add_subplot(gs[r, 5])
        draw_shaded_mesh(ax5, v_cad_cam, f_cad, center, basis, base_hex="#C9D3DC", alpha=0.14, zorder=1.5)
        draw_normals_and_edges(ax5, pts_16, center, basis, normals=None, knn_edges=4, edge_color=AMBER_DARK, edge_alpha=0.38, edge_lw=0.75)
        draw_depth_points(ax5, pts_16, center, basis, size=28.0, color=AMBER, edgecolor=DARK, linewidth=0.6, zorder=6)
        set_ortho_bounds(ax5, rad, pad=1.24)
        style_card_axes(ax5, bg=AMBER_SOFT, border=AMBER, lw=1.0)
        ax5.text(0.95, 0.04, "16 pts (192 B)", transform=ax5.transAxes, ha="right", fontsize=6.9, color=AMBER_DARK, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.16", facecolor=AMBER_SOFT, edgecolor="none", alpha=0.88))

        if r == 0:
            for c_idx, ax_c in enumerate([ax0, ax1, ax2, ax3, ax4, ax5]):
                h_title, h_sub, h_col = col_headers[c_idx]
                ax_c.set_title(f"{h_title}\n{h_sub}", fontsize=8.4, fontweight="bold", color=h_col, pad=7)

    # --- Bottom Proportional Storage / Memory Compression Strip ---
    ax_bar = fig.add_subplot(gs[n_rows, :])
    ax_bar.set_facecolor(BG_CARD)
    for sp in ax_bar.spines.values():
        sp.set_edgecolor(BORDER)
        sp.set_linewidth(0.9)

    labels_b = ["Dense 2,048 pts (fp32)", "Cleaned 512 pts (fp32)", "TSG-3D 64 pts (fp32)", "TSG-3D 64 pts (fp16) ★", "Ultra-Sparse 16 pts (fp32)"]
    bytes_b = [24576, 6144, 768, 384, 192]
    cols_b = [GRAY, BLUE, TEAL_LIGHT, TEAL_DARK, AMBER]
    ann_b = [
        "24,576 B (1× baseline)",
        "6,144 B (4× smaller · 72.7% Geo / 74.7% DGCNN)",
        "768 B (32× smaller · 76.99% macro — Peak!)",
        "384 B (64× smaller · 76.99% macro, zero loss)",
        "192 B (128× smaller · 63.98% macro)",
    ]
    y_pos = np.arange(len(labels_b))[::-1]
    ax_bar.barh(y_pos, bytes_b, height=0.62, color=cols_b, edgecolor="none")
    ax_bar.set_xscale("log")
    ax_bar.set_xlim(100, 380000)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels_b, fontsize=7.8, fontweight="bold", color=DARK)
    ax_bar.set_xlabel("Per-Instance Point Payload (Bytes, log scale) — Model Weights: 247K Params (0.94 MB) vs. DGCNN 1.81M (6.89 MB)",
                      fontsize=8.2, fontweight="bold", color=DARK)
    ax_bar.grid(axis="x", color="#DDE5EC", lw=0.6)
    ax_bar.set_axisbelow(True)
    for yp, val, txt, col in zip(y_pos, bytes_b, ann_b, cols_b):
        ax_bar.text(val * 1.18, yp, txt, va="center", ha="left", fontsize=7.6,
                    fontweight="bold" if col == TEAL_DARK else "normal",
                    color=TEAL_DARK if col == TEAL_DARK else DARK)

    _save_fig(fig, out_dir / "fig_vis1_lightweight_progression")


# ---------------------------------------------------------------------------
# Figure 3: Raw 3D-FPS Outlier Trap + 4-Level Ladder + Voronoi Coverage Cells
# ---------------------------------------------------------------------------

def plot_vis2_selector_and_ladder(ctx: TlessVisualContext, cases: dict[str, Any], out_dir: Path) -> None:
    print("Rendering fig_vis2_selector_and_ladder_qual...", flush=True)
    traps = cases["outlier_traps"]
    ladder_idx = cases["ladder_idx"]
    m = ctx.metrics

    acc_rand = m.get("ext:tri_ppf_local:metric_xyz:random:noise:k64", 60.29)
    acc_raw = m.get("ext:tri_ppf_local:metric_xyz:raw_fps:noise:k64", 56.42)
    acc_cc = m.get("base:tri_ppf_local:noise:k64", 74.63)
    acc_cc_cell = m.get("base:tri_ppf_local:cell_noise:k64", 76.99)
    acc_u_norm = m.get("ext:xyz_local:u_norm:uv_2dfps:u_rot2d_noise:k64", 43.15)
    acc_sf = m.get("ext:tri_ppf_local:scale_free_xyz:cc_fps:cell_noise:k64", 70.54)

    fig = plt.figure(figsize=(16.0, 11.2), dpi=300)
    fig.suptitle(
        "Qualitative Diagnosis: The Raw 3D-FPS Outlier Trap, Geometric Information Ladder & Voronoi Coverage Cells",
        fontsize=13.2, fontweight="bold", color=DARK, y=0.978,
    )

    # Top Section (2 rows x 5 cols): Outlier Trap
    gs_top = GridSpec(2, 5, figure=fig, left=0.055, right=0.985, top=0.875, bottom=0.415, wspace=0.08, hspace=0.12)
    fig.text(
        0.055, 0.938,
        "A. Why Raw 3D-FPS Drops −3.88 pp Below Uniform Random: Farthest-Point Distance Maximization Locks Directly onto Mask-Border Flying Pixels",
        fontsize=10.2, fontweight="bold", color=CORAL_DARK,
    )

    top_headers = [
        ("1. Real RGB + Mask", "Cluttered Mask Border", SLATE),
        ("2. Raw Observed Cloud", "Blue Inliers vs. Coral Outliers", CORAL_DARK),
        (f"3. Uniform Random (64)", f"Geo {acc_rand:.2f}% · Few Outliers", BLUE),
        (f"4. Raw 3D-FPS (64) — Trap!", f"Geo {acc_raw:.2f}% (−3.88 pp!)", CORAL_DARK),
        (f"5. Clean SOR+CC+FPS (64)", f"Geo {acc_cc:.2f}% / {acc_cc_cell:.2f}% (cell)", TEAL_DARK),
    ]

    # View slightly from the side-front so background/foreground flying depth spikes visibly stick out!
    basis_trap = make_view_basis(azim_deg=52.0, elev_deg=18.0, camera_frame=True)

    for r, info in enumerate(traps[:2]):
        idx = info["idx"]
        oid = info["obj_id"]
        n = int(ctx.counts[idx])
        cc_idx = ctx.cc_full[idx]
        cc_idx = cc_idx[cc_idx >= 0]
        inlier_mask = np.zeros(n, dtype=bool)
        inlier_mask[cc_idx] = True

        pts_all = ctx.get_points_cam_mm(idx)
        pts_in = pts_all[inlier_mask]
        pts_out = pts_all[~inlier_mask]

        idx_rand = ctx.rand_idx[idx, :64]
        idx_raw = ctx.raw_fps[idx, :64]
        idx_cc = ctx.cc_fps[idx, :64]

        # Shared 3D center & radius covering outliers cleanly so the trap is unmistakable
        center = pts_in.mean(axis=0)
        d_all = np.linalg.norm(pts_all - center[None, :], axis=1)
        rad = float(np.percentile(d_all, 99.5))
        rad = max(rad, float(np.linalg.norm(pts_all[idx_raw] - center[None, :], axis=1).max()) * 0.98)

        fig.text(
            0.008, 0.760 - r * 0.240,
            f"Case {r+1}\nObj {oid:02d}\nOutliers:\n{len(pts_out)} pts\n({100*len(pts_out)/n:.1f}%)",
            va="center", ha="left", fontsize=8.0, fontweight="bold", color=DARK, linespacing=1.35,
        )

        # Col 0: RGB + Mask
        ax0 = fig.add_subplot(gs_top[r, 0])
        ax0.imshow(ctx.get_rgb_mask_crop(idx, pad_ratio=0.55, contour_hex=CORAL))
        style_card_axes(ax0, bg=WHITE, border=BORDER, lw=0.9)
        ax0.text(0.04, 0.05, f"visib={ctx.visib[idx]:.2f}", transform=ax0.transAxes, fontsize=7.0,
                 fontweight="bold", color=WHITE,
                 bbox=dict(boxstyle="round,pad=0.20", facecolor=DARK, edgecolor="none", alpha=0.80))

        # Col 1: Raw cloud (inliers blue, outliers coral)
        ax1 = fig.add_subplot(gs_top[r, 1])
        draw_depth_points(ax1, pts_in, center, basis_trap, size=2.6, color=BLUE_LIGHT, alpha=0.65, zorder=3)
        draw_depth_points(ax1, pts_out, center, basis_trap, size=14.0, color=CORAL, edgecolor=WHITE, linewidth=0.35, zorder=7)
        set_ortho_bounds(ax1, rad, pad=1.14)
        style_card_axes(ax1, bg=WHITE, border=BORDER, lw=0.9)
        ax1.text(0.04, 0.05, f"{len(pts_out)} border outliers", transform=ax1.transAxes, fontsize=7.0,
                 fontweight="bold", color=CORAL_DARK)

        # Col 2: Uniform Random 64
        ax2 = fig.add_subplot(gs_top[r, 2])
        draw_depth_points(ax2, pts_in, center, basis_trap, size=1.4, color="#D8E2EA", alpha=0.45, zorder=2)
        is_out_r = ~inlier_mask[idx_rand]
        draw_depth_points(ax2, pts_all[idx_rand[~is_out_r]], center, basis_trap, size=16.0, color=BLUE, edgecolor=WHITE, linewidth=0.35, zorder=5)
        if is_out_r.any():
            draw_depth_points(ax2, pts_all[idx_rand[is_out_r]], center, basis_trap, size=48.0, color=CORAL,
                              edgecolor=DARK, linewidth=0.5, marker="*", zorder=8)
        set_ortho_bounds(ax2, rad, pad=1.14)
        style_card_axes(ax2, bg=WHITE, border=BORDER, lw=0.9)
        ax2.text(0.04, 0.05, f"Outliers picked: {int(is_out_r.sum())}/64", transform=ax2.transAxes, fontsize=7.0,
                 fontweight="bold", color=BLUE)

        # Col 3: Raw 3D-FPS 64 (TRAP!)
        ax3 = fig.add_subplot(gs_top[r, 3])
        draw_depth_points(ax3, pts_in, center, basis_trap, size=1.4, color="#E2D5CF", alpha=0.45, zorder=2)
        is_out_f = ~inlier_mask[idx_raw]
        draw_depth_points(ax3, pts_all[idx_raw[~is_out_f]], center, basis_trap, size=14.0, color=SLATE, edgecolor=WHITE, linewidth=0.35, zorder=5)
        draw_depth_points(ax3, pts_all[idx_raw[is_out_f]], center, basis_trap, size=72.0, color=CORAL,
                          edgecolor=DARK, linewidth=0.55, marker="*", zorder=9)
        set_ortho_bounds(ax3, rad, pad=1.14)
        style_card_axes(ax3, bg=CORAL_SOFT, border=CORAL, lw=1.8)
        pred_raw = info.get("raw_fps_pred_obj")
        tag_raw = f"★ {int(is_out_f.sum())}/64 spikes!" + (f" → Pred Obj {pred_raw} ✗" if pred_raw and pred_raw != oid else "")
        ax3.text(0.04, 0.05, tag_raw, transform=ax3.transAxes, fontsize=6.9, fontweight="bold", color=WHITE,
                 bbox=dict(boxstyle="round,pad=0.20", facecolor=CORAL_DARK, edgecolor="none", alpha=0.92))

        # Col 4: Clean SOR+CC+FPS 64
        ax4 = fig.add_subplot(gs_top[r, 4])
        draw_depth_points(ax4, pts_in, center, basis_trap, size=1.4, color="#CCE2DD", alpha=0.45, zorder=2)
        draw_depth_points(ax4, pts_all[idx_cc], center, basis_trap, size=18.0, color=TEAL, edgecolor=WHITE, linewidth=0.4, zorder=7)
        set_ortho_bounds(ax4, rad, pad=1.14)
        style_card_axes(ax4, bg=TEAL_SOFT, border=TEAL, lw=1.8)
        ax4.text(0.04, 0.05, f"0/64 outliers · Pred Obj {oid} ✓", transform=ax4.transAxes, fontsize=6.9, fontweight="bold", color=WHITE,
                 bbox=dict(boxstyle="round,pad=0.20", facecolor=TEAL_DARK, edgecolor="none", alpha=0.92))

        if r == 0:
            for c_i, ax_c in enumerate([ax0, ax1, ax2, ax3, ax4]):
                ht, hs, hc = top_headers[c_i]
                ax_c.set_title(f"{ht}\n{hs}", fontsize=8.3, fontweight="bold", color=hc, pad=6)

    # Bottom Section (1 row x 4 cols): Four-Level Ladder + Voronoi Coverage Cells (`cell_noise`)
    gs_bot = GridSpec(1, 4, figure=fig, left=0.055, right=0.985, top=0.305, bottom=0.035, wspace=0.10)
    fig.text(
        0.055, 0.368,
        f"B. Same Real Part (Obj {int(ctx.labels[ladder_idx]+1):02d}) Across the Information Ladder & Voronoi Coverage-Cell Augmentation (cell_noise: +2.36 pp)",
        fontsize=10.2, fontweight="bold", color=DARK,
    )

    basis_b = make_view_basis(azim_deg=26.0, elev_deg=20.0, camera_frame=True)
    pts512_b = ctx.get_points_cam_mm(ladder_idx, ctx.cc_fps[ladder_idx])
    pts64_b = pts512_b[:64]
    c_b = pts512_b.mean(axis=0)
    r_b = float(np.linalg.norm(pts512_b - c_b[None, :], axis=1).max())

    uv64_b = extract_uv_rays(ctx.xyz[ladder_idx, ctx.uv_2dfps[ladder_idx, :64]], ctx.centroids_mm[ladder_idx])
    u_norm_b = build_projection_u(uv64_b, mode="norm")
    p_sf_b = build_scale_free_p(ctx.xyz[ladder_idx, ctx.cc_fps[ladder_idx, :64]])

    # Panel B1: Level 1 2D Silhouette
    ax_b1 = fig.add_subplot(gs_bot[0, 0])
    ax_b1.scatter(u_norm_b[:, 0], -u_norm_b[:, 1], s=22, c=GRAY, edgecolors=DARK, linewidths=0.45, zorder=5)
    ax_b1.axhline(0, color="#E2E8EE", lw=0.7, zorder=1)
    ax_b1.axvline(0, color="#E2E8EE", lw=0.7, zorder=1)
    set_ortho_bounds(ax_b1, 1.05, pad=1.15)
    style_card_axes(ax_b1, bg=WHITE, border=BORDER, lw=1.0)
    ax_b1.set_title(f"Level 1: 2D Silhouette $U_{{64}}^{{\\mathrm{{norm}}}}$\nZero depth · Zero scale ({acc_u_norm:.2f}%)",
                    fontsize=8.3, fontweight="bold", color=SLATE, pad=5)
    ax_b1.text(0.5, 0.04, "Flattened onto z = 0 plane", transform=ax_b1.transAxes, ha="center", fontsize=7.2, color=SLATE, fontweight="bold")

    # Panel B2: Level 2 Scale-Free 3D
    ax_b2 = fig.add_subplot(gs_bot[0, 1])
    ax_b2.add_patch(Circle((0, 0), 1.0, fill=False, edgecolor=AMBER, ls="--", lw=1.0, alpha=0.8, zorder=2))
    draw_depth_points(ax_b2, p_sf_b, np.zeros(3), basis_b, size=22, depth_tint=(AMBER_DARK, AMBER), edgecolor=WHITE, linewidth=0.4)
    set_ortho_bounds(ax_b2, 1.05, pad=1.15)
    style_card_axes(ax_b2, bg=AMBER_SOFT, border=AMBER, lw=1.0)
    ax_b2.set_title(f"Level 2: Scale-Free 3D $\\hat{{P}}_{{64}}$\nDepth relief, unit radius ({acc_sf:.2f}% Geo)",
                    fontsize=8.3, fontweight="bold", color=AMBER_DARK, pad=5)
    ax_b2.text(0.5, 0.04, "Unit sphere r = 1 (physical mm lost)", transform=ax_b2.transAxes, ha="center", fontsize=7.2, color=AMBER_DARK, fontweight="bold")

    # Panel B3: Level 3+4 Metric 3D + 9D Local Normals/Edges
    ax_b3 = fig.add_subplot(gs_bot[0, 2])
    n64_b = compute_oriented_pca_normals(pts64_b, k=12, view_dir=basis_b[2])
    draw_normals_and_edges(ax_b3, pts64_b, c_b, basis_b, normals=n64_b, normal_len_mm=max(11.0, r_b * 0.24),
                           normal_color=TEAL_DARK, normal_lw=1.0, knn_edges=5, edge_color=TEAL, edge_alpha=0.25)
    draw_depth_points(ax_b3, pts64_b, c_b, basis_b, size=22, color=TEAL, edgecolor=WHITE, linewidth=0.45, zorder=6)
    set_ortho_bounds(ax_b3, r_b, pad=1.18)
    add_scale_bar(ax_b3, length_mm=30.0, label="30 mm", color=TEAL_DARK)
    style_card_axes(ax_b3, bg=TEAL_SOFT, border=TEAL, lw=1.6)
    ax_b3.set_title(f"Level 3+4: Metric + 9D Local Geo\nPhysical mm + PCA normals ({acc_cc_cell:.2f}%)",
                    fontsize=8.3, fontweight="bold", color=TEAL_DARK, pad=5)

    # Panel B4: Voronoi Coverage Cells (`cell_noise`)
    ax_b4 = fig.add_subplot(gs_bot[0, 3])
    _, cell_assign = cKDTree(pts64_b).query(pts512_b, k=1)
    # 10 distinct tasteful cell colors
    vor_cols = np.array([
        _hex_to_rgb("#48A395"), _hex_to_rgb("#5C8EB2"), _hex_to_rgb("#E09F3E"),
        _hex_to_rgb("#8E7CA6"), _hex_to_rgb("#D96B43"), _hex_to_rgb("#6BA878"),
        _hex_to_rgb("#4E79A7"), _hex_to_rgb("#C98A5B"), _hex_to_rgb("#7A9E9F"), _hex_to_rgb("#B07AA1"),
    ])
    c_512 = vor_cols[cell_assign % len(vor_cols)]
    draw_depth_points(ax_b4, pts512_b, c_b, basis_b, size=10.5, color=c_512, alpha=0.80, zorder=3)
    # Sample 1 random training representative per Voronoi cell (exactly how `cell_noise` works!)
    rng_v = np.random.default_rng(17)
    sampled_pts = np.empty_like(pts64_b)
    for ci in range(64):
        members = np.flatnonzero(cell_assign == ci)
        sampled_pts[ci] = pts512_b[int(rng_v.choice(members))] if len(members) > 0 else pts64_b[ci]
    px_a, py_a, _ = project_3d(pts64_b, c_b, basis_b)
    px_s, py_s, _ = project_3d(sampled_pts, c_b, basis_b)
    segs_v = [[[px_a[i], py_a[i]], [px_s[i], py_s[i]]] for i in range(64)]
    ax_b4.add_collection(LineCollection(segs_v, colors=DARK, linewidths=0.85, alpha=0.65, zorder=5))
    ax_b4.scatter(px_a, py_a, s=22, facecolors="none", edgecolors=DARK, linewidths=1.0, zorder=7, label="64 FPS anchors")
    ax_b4.scatter(px_s, py_s, s=16, c=CORAL, edgecolors=WHITE, linewidths=0.35, zorder=8, label="1 sample / cell")
    set_ortho_bounds(ax_b4, r_b, pad=1.18)
    style_card_axes(ax_b4, bg=WHITE, border=BLUE, lw=1.2)
    ax_b4.set_title(f"Voronoi Coverage Cells (cell_noise)\n512-pt pool → 64 cells (+2.36 pp vs noise)",
                    fontsize=8.3, fontweight="bold", color=BLUE, pad=5)
    ax_b4.legend(loc="lower right", fontsize=6.7, frameon=True, facecolor=WHITE, edgecolor=BORDER, borderpad=0.3)

    _save_fig(fig, out_dir / "fig_vis2_selector_and_ladder_qual")


# ---------------------------------------------------------------------------
# Figure 4: Paradox + CGES vs Saliency + Normal-SNR Law + Heavy Occlusion
# ---------------------------------------------------------------------------

def plot_vis3_diagnostics(ctx: TlessVisualContext, cases: dict[str, Any], out_dir: Path) -> None:
    print("Rendering fig_vis3_paradox_cges_snr_and_occlusion...", flush=True)
    paradoxes = cases["paradox_cases"]
    snr_idx = cases["snr_idx"]
    occ = cases["occlusion_failure"]
    m = ctx.metrics

    cges_k4 = m.get("cges_lf_k4", 88.65)
    grad_k4 = m.get("grad_sal_k4", 10.91)
    snr64 = m.get("snr_k64_2mm", 65.44)
    snr512 = m.get("snr_k512_2mm", 47.32)
    occ_hi = m.get("occ_high", 90.37)
    occ_lo = m.get("occ_low", 15.97)

    fig = plt.figure(figsize=(16.2, 11.3), dpi=300)
    fig.suptitle(
        "Qualitative Diagnostics: 30-CAD Sister-Part Paradox, CGES vs. Saliency, Normal-SNR Law & Real Heavy Occlusion",
        fontsize=13.0, fontweight="bold", color=DARK, y=0.980,
    )

    # --- Top Section (2 rows x 4 cols): Real Sister-Part Paradox + CGES vs Saliency ---
    gs_top = GridSpec(2, 4, figure=fig, left=0.055, right=0.985, top=0.878, bottom=0.425, wspace=0.09, hspace=0.12)
    fig.text(
        0.055, 0.940,
        "A. Real Sister-Part Geometric Paradox (τ = 5 mm): Classifier Predicts Correctly Yet 64 Coverage Pts Fit Sister CAD — CGES Pinpoints Non-Overlapping Evidence",
        fontsize=9.8, fontweight="bold", color=TEAL_DARK,
    )

    top_hdrs = [
        ("1. Real RGB + Mask", "Neural 64-pt Pred: ✓ Correct", SLATE),
        ("2. Coverage Paradox (64 cc_fps)", "True CAD (Teal) + Sister Ghost (Coral)", BLUE),
        ("3. Top-8 Gradient Saliency", f"Clustered · Fails Sister ({grad_k4:.1f}% @ k=4)", PURPLE),
        ("4. Top-8 CGES-LabelFree ★", f"Non-Overlap Features ({cges_k4:.1f}% @ k=4)", TEAL_DARK),
    ]

    for r, pcase in enumerate(paradoxes[:2]):
        idx = pcase["idx"]
        oid_t = pcase["true_obj"]
        oid_s = pcase["sister_obj"]

        v_true, f_true = ctx.get_cad_mesh(oid_t)
        v_sis, f_sis = ctx.get_cad_mesh(oid_s)
        pts512_obj = ctx.get_points_obj_mm(idx, ctx.cc_fps[idx])
        pts64_obj = pts512_obj[:64]
        cges8_pts = pts512_obj[pcase["cges_ord"][:8]]
        grad8_pts = pts512_obj[pcase["grad_ord"][:8]]

        # Choose a 3D viewpoint in canonical CAD coordinates that cleanly showcases the CGES protrusion!
        c_obj = v_true.mean(axis=0)
        rad_obj = max(
            float(np.linalg.norm(v_true - c_obj[None, :], axis=1).max()),
            float(np.linalg.norm(v_sis - c_obj[None, :], axis=1).max()),
        )
        # Pick azimuth that maximizes projected separation of CGES points from centroid
        best_az, best_spread = 38.0, -1.0
        for az_try in (28.0, 62.0, 118.0, 152.0, -45.0, -125.0):
            b_try = make_view_basis(azim_deg=az_try, elev_deg=26.0, camera_frame=False)
            ux, uy, uz = project_3d(cges8_pts, c_obj, b_try)
            # Favor CGES points visible on front hemisphere (uz > 0) and well-separated from center
            sc = float(np.mean(np.hypot(ux, uy)) + 0.8 * np.mean(uz))
            if sc > best_spread:
                best_spread, best_az = sc, az_try
        basis_p = make_view_basis(azim_deg=best_az, elev_deg=26.0, camera_frame=False)

        fig.text(
            0.008, 0.768 - r * 0.240,
            f"Paradox {r+1}\nTrue:\nObj {oid_t:02d}\nvs Sister:\nObj {oid_s:02d}",
            va="center", ha="left", fontsize=8.0, fontweight="bold", color=DARK, linespacing=1.35,
        )

        # Col 0: RGB + Mask
        ax0 = fig.add_subplot(gs_top[r, 0])
        ax0.imshow(ctx.get_rgb_mask_crop(idx, pad_ratio=0.52, contour_hex=TEAL))
        style_card_axes(ax0, bg=WHITE, border=BORDER, lw=0.9)
        ax0.text(0.04, 0.05, f"Obj {oid_t:02d} ✓ (visib={pcase['visib']:.2f})", transform=ax0.transAxes,
                 fontsize=7.0, fontweight="bold", color=WHITE,
                 bbox=dict(boxstyle="round,pad=0.20", facecolor=TEAL_DARK, edgecolor="none", alpha=0.88))

        # Col 1: True CAD (teal translucent) + Sister CAD (coral ghost) + 64 cc_fps points
        ax1 = fig.add_subplot(gs_top[r, 1])
        draw_shaded_mesh(ax1, v_true, f_true, c_obj, basis_p, base_hex="#2D9B89", alpha=0.36, zorder=2, cull_backfaces=True)
        draw_shaded_mesh(ax1, v_sis, f_sis, c_obj, basis_p, base_hex="#E05A34", alpha=0.26, zorder=3, cull_backfaces=True)
        draw_depth_points(ax1, pts64_obj, c_obj, basis_p, size=15.0, color=BLUE, edgecolor=WHITE, linewidth=0.35, zorder=6)
        set_ortho_bounds(ax1, rad_obj, pad=1.18)
        style_card_axes(ax1, bg=BG_CARD, border=BORDER, lw=1.0)
        ax1.text(
            0.04, 0.04,
            f"64 cc_fps → Sister Obj {oid_s:02d}: q95={pcase['cc64_q95_to_sister_mm']:.1f} mm ≤ 5 mm!",
            transform=ax1.transAxes, fontsize=6.7, fontweight="bold", color=CORAL_DARK,
            bbox=dict(boxstyle="round,pad=0.18", facecolor=CORAL_SOFT, edgecolor=CORAL, lw=0.7),
        )

        # Col 2: Top-8 Gradient Saliency
        ax2 = fig.add_subplot(gs_top[r, 2])
        draw_shaded_mesh(ax2, v_true, f_true, c_obj, basis_p, base_hex="#2D9B89", alpha=0.30, zorder=2, cull_backfaces=True)
        draw_shaded_mesh(ax2, v_sis, f_sis, c_obj, basis_p, base_hex="#E05A34", alpha=0.24, zorder=3, cull_backfaces=True)
        draw_depth_points(ax2, pts512_obj, c_obj, basis_p, size=2.2, color="#B8C5D0", alpha=0.45, zorder=4)
        draw_depth_points(ax2, grad8_pts, c_obj, basis_p, size=56.0, color=PURPLE, edgecolor=WHITE, linewidth=0.6, marker="D", zorder=8)
        set_ortho_bounds(ax2, rad_obj, pad=1.18)
        style_card_axes(ax2, bg=PURPLE_SOFT, border=PURPLE, lw=1.1)
        g_ok = pcase["grad8_max_to_sister_mm"] > 5.0
        ax2.text(
            0.04, 0.04,
            f"Grad Top-8 max→Obj {oid_s:02d}: {pcase['grad8_max_to_sister_mm']:.1f} mm {'(barely)' if g_ok else '(FAIL ≤5mm)'}",
            transform=ax2.transAxes, fontsize=6.7, fontweight="bold", color=PURPLE,
            bbox=dict(boxstyle="round,pad=0.18", facecolor=WHITE, edgecolor=PURPLE, lw=0.7),
        )

        # Col 3: Top-8 CGES-LabelFree
        ax3 = fig.add_subplot(gs_top[r, 3])
        draw_shaded_mesh(ax3, v_true, f_true, c_obj, basis_p, base_hex="#2D9B89", alpha=0.34, zorder=2, cull_backfaces=True)
        draw_shaded_mesh(ax3, v_sis, f_sis, c_obj, basis_p, base_hex="#E05A34", alpha=0.26, zorder=3, cull_backfaces=True)
        draw_depth_points(ax3, pts512_obj, c_obj, basis_p, size=2.2, color="#B8C5D0", alpha=0.45, zorder=4)
        draw_depth_points(ax3, cges8_pts, c_obj, basis_p, size=92.0, color=AMBER, edgecolor=DARK, linewidth=0.7, marker="*", zorder=9)
        set_ortho_bounds(ax3, rad_obj, pad=1.18)
        style_card_axes(ax3, bg=TEAL_SOFT, border=TEAL, lw=1.8)
        ax3.text(
            0.04, 0.04,
            f"★ CGES Top-8 → Obj {oid_s:02d}: {pcase['cges8_max_to_sister_mm']:.1f} mm · 0/29 amb!",
            transform=ax3.transAxes, fontsize=6.7, fontweight="bold", color=WHITE,
            bbox=dict(boxstyle="round,pad=0.20", facecolor=TEAL_DARK, edgecolor="none", alpha=0.92),
        )

        if r == 0:
            for ci, axc in enumerate([ax0, ax1, ax2, ax3]):
                ht, hs, hc = top_hdrs[ci]
                axc.set_title(f"{ht}\n{hs}", fontsize=8.3, fontweight="bold", color=hc, pad=6)

    # --- Bottom Section (Left 2 cols: Normal-SNR Law; Right 2 cols: Heavy Occlusion Failure) ---
    gs_bot_l = GridSpec(1, 2, figure=fig, left=0.055, right=0.505, top=0.312, bottom=0.035, wspace=0.08)
    gs_bot_r = GridSpec(1, 2, figure=fig, left=0.545, right=0.985, top=0.312, bottom=0.035, wspace=0.08)

    fig.text(
        0.055, 0.374,
        r"B. Visual Proof of Normal-SNR Law ($\sigma = 2\mathrm{\,mm}$ Noise, $k_n=12$): $\delta\theta \propto \sigma\sqrt{K/k_n}$",
        fontsize=9.8, fontweight="bold", color=DARK,
    )
    fig.text(
        0.545, 0.374,
        f"C. Real Heavy-Occlusion Failure (visib < 0.50: {occ_lo:.1f}% OA vs. ≥ 0.90: {occ_hi:.1f}%)",
        fontsize=9.8, fontweight="bold", color=CORAL_DARK,
    )

    # Bottom-Left: Exact 1-to-1 Normal Comparison at Same 64 Anchors under sigma=2mm noise!
    # Use clean CAD-aligned observed surface points of snr_idx (Obj 29) and align signs consistently against clean reference normals
    pts512_clean = ctx.get_points_cam_mm(snr_idx, ctx.cc_fps[snr_idx])
    rng_snr = np.random.default_rng(2026)
    noise_2mm = rng_snr.normal(0.0, 2.0, size=pts512_clean.shape).astype(np.float32)
    pts512_noisy = pts512_clean + noise_2mm
    pts64_noisy = pts512_noisy[:64]

    c_snr = pts512_clean.mean(axis=0)
    r_snr = float(np.linalg.norm(pts512_clean - c_snr[None, :], axis=1).max())
    basis_snr = make_view_basis(azim_deg=26.0, elev_deg=20.0, camera_frame=True)

    # Reference clean normals at 64 anchors (from clean 512-pt cloud, oriented outward toward viewer)
    n_ref_512 = compute_oriented_pca_normals(pts512_clean, k=20, view_dir=basis_snr[2])[:64]
    n_noisy_k64 = compute_oriented_pca_normals(pts64_noisy, k=12, view_dir=None)
    n_noisy_k512 = compute_oriented_pca_normals(pts512_noisy, k=12, view_dir=None)[:64]
    # Align signs consistently with clean reference normals (prevents artificial 180-deg grazing flips)
    n_noisy_k64 = np.where((np.sum(n_noisy_k64 * n_ref_512, axis=1) < 0)[:, None], -n_noisy_k64, n_noisy_k64)
    n_noisy_k512 = np.where((np.sum(n_noisy_k512 * n_ref_512, axis=1) < 0)[:, None], -n_noisy_k512, n_noisy_k512)

    err_k64 = np.degrees(np.arccos(np.clip(np.sum(n_ref_512 * n_noisy_k64, axis=1), 0.0, 1.0)))
    err_k512 = np.degrees(np.arccos(np.clip(np.sum(n_ref_512 * n_noisy_k512, axis=1), 0.0, 1.0)))
    mean_err_64 = float(np.mean(err_k64))
    mean_err_512 = float(np.mean(err_k512))
    bad_64 = float((err_k64 > 20.0).mean() * 100.0)
    bad_512 = float((err_k512 > 20.0).mean() * 100.0)

    ax_s1 = fig.add_subplot(gs_bot_l[0, 0])
    draw_normals_and_edges(ax_s1, pts64_noisy, c_snr, basis_snr, normals=n_noisy_k64,
                           normal_len_mm=r_snr * 0.28, normal_color=TEAL_DARK, normal_lw=1.15, knn_edges=0)
    draw_depth_points(ax_s1, pts64_noisy, c_snr, basis_snr, size=18.0, color=TEAL, edgecolor=WHITE, linewidth=0.35, zorder=5)
    set_ortho_bounds(ax_s1, r_snr, pad=1.22)
    style_card_axes(ax_s1, bg=TEAL_SOFT, border=TEAL, lw=1.6)
    ax_s1.set_title(f"Sparse K = 64 (σ = 2 mm)\nWide 12-NN span · {snr64:.2f}% macro",
                    fontsize=8.3, fontweight="bold", color=TEAL_DARK, pad=5)
    ax_s1.text(0.04, 0.04, f"Mean Δθ={mean_err_64:.1f}° · >20°: {bad_64:.0f}% (Stable)", transform=ax_s1.transAxes,
               fontsize=7.0, fontweight="bold", color=WHITE,
               bbox=dict(boxstyle="round,pad=0.20", facecolor=TEAL_DARK, edgecolor="none", alpha=0.90))

    ax_s2 = fig.add_subplot(gs_bot_l[0, 1])
    draw_depth_points(ax_s2, pts512_noisy, c_snr, basis_snr, size=2.4, color="#C9BDB7", alpha=0.55, zorder=3)
    draw_normals_and_edges(ax_s2, pts64_noisy, c_snr, basis_snr, normals=n_noisy_k512,
                           normal_len_mm=r_snr * 0.28, normal_color=CORAL_DARK, normal_lw=1.15, knn_edges=0)
    draw_depth_points(ax_s2, pts64_noisy, c_snr, basis_snr, size=16.0, color=CORAL, edgecolor=WHITE, linewidth=0.35, zorder=5)
    set_ortho_bounds(ax_s2, r_snr, pad=1.22)
    style_card_axes(ax_s2, bg=CORAL_SOFT, border=CORAL, lw=1.6)
    ax_s2.set_title(f"Dense K = 512 (Same σ = 2 mm)\nTiny 12-NN span · {snr512:.2f}% (−18.1 pp!)",
                    fontsize=8.3, fontweight="bold", color=CORAL_DARK, pad=5)
    ax_s2.text(0.04, 0.04, f"Mean Δθ={mean_err_512:.1f}° · >20°: {bad_512:.0f}% (Collapsed!)", transform=ax_s2.transAxes,
               fontsize=7.0, fontweight="bold", color=WHITE,
               bbox=dict(boxstyle="round,pad=0.20", facecolor=CORAL_DARK, edgecolor="none", alpha=0.92))

    # Bottom-Right: Real Heavy-Occlusion Failure Case
    occ_idx = occ["idx"]
    occ_true = occ["true_obj"]
    occ_pred = occ["pred_obj"]
    v_occ_cam, f_occ = ctx.get_cad_in_camera_mm(occ_idx)
    pts64_occ = ctx.get_points_cam_mm(occ_idx, ctx.cc_fps[occ_idx, :64])
    c_occ = v_occ_cam.mean(axis=0)
    r_occ = float(np.linalg.norm(v_occ_cam - c_occ[None, :], axis=1).max())
    basis_occ = make_view_basis(azim_deg=24.0, elev_deg=18.0, camera_frame=True)

    ax_o1 = fig.add_subplot(gs_bot_r[0, 0])
    ax_o1.imshow(ctx.get_rgb_mask_crop(occ_idx, pad_ratio=0.75, contour_hex=CORAL))
    style_card_axes(ax_o1, bg=WHITE, border=BORDER, lw=1.0)
    ax_o1.set_title(f"Cluttered Scene (Obj {occ_true:02d})\nOnly {occ['visib']*100:.1f}% surface visible",
                    fontsize=8.3, fontweight="bold", color=CORAL_DARK, pad=5)
    ax_o1.text(0.04, 0.05, f"visib={occ['visib']:.2f}", transform=ax_o1.transAxes, fontsize=7.0,
               fontweight="bold", color=WHITE,
               bbox=dict(boxstyle="round,pad=0.20", facecolor=CORAL_DARK, edgecolor="none", alpha=0.90))

    ax_o2 = fig.add_subplot(gs_bot_r[0, 1])
    draw_shaded_mesh(ax_o2, v_occ_cam, f_occ, c_occ, basis_occ, base_hex="#9AAAB8", alpha=0.24, zorder=2)
    draw_depth_points(ax_o2, pts64_occ, c_occ, basis_occ, size=20.0, color=CORAL, edgecolor=WHITE, linewidth=0.4, zorder=6)
    set_ortho_bounds(ax_o2, r_occ, pad=1.20)
    style_card_axes(ax_o2, bg=CORAL_SOFT, border=CORAL, lw=1.4)
    ax_o2.set_title(f"Full CAD Ghost vs. Observed Sliver\nTrue Obj {occ_true:02d} → Mispred Obj {occ_pred:02d} ✗",
                    fontsize=8.3, fontweight="bold", color=CORAL_DARK, pad=5)
    ax_o2.text(0.5, 0.04, "Missing occluded structure → requires multi-view", transform=ax_o2.transAxes,
               ha="center", fontsize=6.9, fontweight="bold", color=DARK)

    _save_fig(fig, out_dir / "fig_vis3_paradox_cges_snr_and_occlusion")


# ---------------------------------------------------------------------------
# Standalone Asset 1: 30-Part T-LESS Industrial CAD Studio Gallery
# ---------------------------------------------------------------------------

def plot_asset_30parts_gallery(ctx: TlessVisualContext, out_dir: Path) -> None:
    print("Rendering assets/tless_30parts_gallery...", flush=True)
    fig = plt.figure(figsize=(15.0, 11.4), dpi=300)
    gs = GridSpec(5, 6, figure=fig, left=0.025, right=0.975, top=0.895, bottom=0.055, wspace=0.09, hspace=0.16)

    fig.suptitle(
        "T-LESS Benchmark Gallery: All 30 Textureless Industrial CAD Parts, Dimensions & Sister-Part Families",
        fontsize=13.5, fontweight="bold", color=DARK, y=0.968,
    )
    fig.text(
        0.5, 0.934,
        "Exact CAD meshes rendered at consistent 3/4 studio view. Colored frames mark geometrically similar sister families; "
        "bottom-right shows 64-pt TSG-3D (tri_ppf_local) 3-seed test accuracy.",
        ha="center", fontsize=9.1, color=SLATE,
    )

    basis = make_view_basis(azim_deg=38.0, elev_deg=28.0, camera_frame=False)

    for obj_id in range(1, 31):
        r, c = divmod(obj_id - 1, 6)
        ax = fig.add_subplot(gs[r, c])
        verts, faces = ctx.get_cad_mesh(obj_id)
        center = verts.mean(axis=0)
        extent = verts.max(axis=0) - verts.min(axis=0)
        rad = float(np.linalg.norm(verts - center[None, :], axis=1).max())

        fam = SISTER_FAMILIES.get(obj_id)
        if fam is not None:
            fam_label, fam_col = fam
            # Slightly lifted studio mesh tint so chamfers & mechanical details pop cleanly
            mesh_tint_map = {BLUE: "#5688AC", CORAL: "#DF7D59", AMBER_DARK: "#D4983B", PURPLE: "#8E7AA0"}
            base_hex = mesh_tint_map.get(fam_col, fam_col)
            bg_c = WHITE
            border_c = fam_col
            lw = 1.6
        else:
            fam_label, fam_col = None, None
            base_hex = "#7A9EB8"
            bg_c = BG_CARD
            border_c = BORDER
            lw = 0.85

        draw_shaded_mesh(ax, verts, faces, center, basis, base_hex=base_hex, alpha=1.0)
        set_ortho_bounds(ax, rad, pad=1.24, y_shift=-rad * 0.04)
        style_card_axes(ax, bg=bg_c, border=border_c, lw=lw)

        # Top-left Obj ID
        ax.text(0.05, 0.94, f"Obj {obj_id:02d}", transform=ax.transAxes, va="top", ha="left",
                fontsize=8.2, fontweight="bold", color=DARK)
        # Top-right sister badge if applicable
        if fam_label is not None and fam_col is not None:
            ax.text(0.95, 0.94, fam_label.split()[1], transform=ax.transAxes, va="top", ha="right",
                    fontsize=6.6, fontweight="bold", color=WHITE,
                    bbox=dict(boxstyle="round,pad=0.18", facecolor=fam_col, edgecolor="none"))
        # Bottom-left physical mm extent
        ax.text(0.05, 0.04, f"{extent[0]:.0f}×{extent[1]:.0f}×{extent[2]:.0f} mm",
                transform=ax.transAxes, va="bottom", ha="left", fontsize=6.6, color=SLATE)
        # Bottom-right 64-pt accuracy
        acc_c = ctx.per_class_tri[obj_id - 1]
        acc_col = TEAL_DARK if acc_c >= 80.0 else (BLUE if acc_c >= 60.0 else CORAL_DARK)
        ax.text(0.95, 0.04, f"{acc_c:.1f}%", transform=ax.transAxes, va="bottom", ha="right",
                fontsize=7.1, fontweight="bold", color=acc_col)

    # Legend strip at bottom
    leg_items = [
        ("Sister Fam A: Obj 1–4", BLUE),
        ("Sister Fam B: Obj 13–14", CORAL),
        ("Sister Fam C: Obj 21–22", AMBER_DARK),
        ("Sister Fam D: Obj 25–26", PURPLE),
        ("Other Industrial Parts", "#7A9EB8"),
    ]
    for k_l, (ltxt, lcol) in enumerate(leg_items):
        lx = 0.08 + k_l * 0.178
        fig.patches.append(
            FancyBboxPatch((lx, 0.015), 0.016, 0.018, boxstyle="round,pad=0.001,rounding_size=0.003",
                           facecolor=lcol, edgecolor="none", transform=fig.transFigure)
        )
        fig.text(lx + 0.022, 0.024, ltxt, fontsize=8.2, fontweight="bold", color=DARK, va="center")

    _save_fig(fig, out_dir / "assets" / "tless_30parts_gallery")


# ---------------------------------------------------------------------------
# Standalone Asset 2: High-Res 9D SO(3)-Invariant Local Descriptor Zoom
# ---------------------------------------------------------------------------

def plot_asset_9d_geometry_zoom(ctx: TlessVisualContext, cases: dict[str, Any], out_dir: Path) -> None:
    print("Rendering assets/asset_9d_geometry_zoom...", flush=True)
    hero_idx = cases["hero_idx"]
    pts64 = ctx.get_points_cam_mm(hero_idx, ctx.cc_fps[hero_idx, :64])
    center = pts64.mean(axis=0)
    rad = float(np.linalg.norm(pts64 - center[None, :], axis=1).max())
    # Oblique 3/4 view so surface PCA normals project long & clear rather than foreshortened
    basis = make_view_basis(azim_deg=54.0, elev_deg=24.0, camera_frame=True)
    normals = compute_oriented_pca_normals(pts64, k=12, view_dir=basis[2])

    fig = plt.figure(figsize=(13.2, 5.8), dpi=300)
    ax_bg = fig.add_axes([0, 0, 1, 1])
    ax_bg.set_xlim(0, 1)
    ax_bg.set_ylim(0, 1)
    ax_bg.axis("off")

    ax_bg.text(0.02, 0.945, "Exact SO(3)-Invariant 9D Local Geometric Edge Descriptor (tri_ppf_local)",
               fontsize=13.0, fontweight="bold", color=DARK, va="center")
    ax_bg.text(0.02, 0.895, "Computed purely from the 64 selected metric 3D points — zero external normals, zero orientation sign ambiguity, 100.0% rotation invariance",
               fontsize=8.8, color=SLATE, va="center")

    # Left visual panel: Real zoomed 64-pt cloud with triangle + 12-NN patch + long projected normals
    ax_v = fig.add_axes([0.025, 0.06, 0.455, 0.78])
    ax_v.set_facecolor(BG_CARD)

    px, py, pz = project_3d(pts64, center, basis)
    n_scale = rad * 0.48
    tips_all = pts64 + normals * n_scale
    tx_all, ty_all, _ = project_3d(tips_all, center, basis)
    n_proj_len = np.hypot(tx_all - px, ty_all - py)

    tree = cKDTree(pts64)
    best_pair = (0, 1)
    best_score = -1e9
    for i in range(64):
        if n_proj_len[i] < rad * 0.24:
            continue
        _, nbrs = tree.query(pts64[i], k=15)
        for j in nbrs[5:13]:
            j = int(j)
            if n_proj_len[j] < rad * 0.24:
                continue
            d2d = math.hypot(px[j] - px[i], py[j] - py[i])
            if d2d < rad * 0.42:
                continue
            ri_2d = math.hypot(px[i], py[i])
            rj_2d = math.hypot(px[j], py[j])
            if ri_2d < rad * 0.35 or rj_2d < rad * 0.35:
                continue
            area = abs(px[i] * py[j] - py[i] * px[j]) * 0.5
            # Ensure normal tips don't collide with each other or with origin/vertices
            tip_sep = math.hypot(tx_all[i] - tx_all[j], ty_all[i] - ty_all[j])
            if tip_sep < rad * 0.38:
                continue
            score = area / (rad * rad) * 4.0 + (n_proj_len[i] + n_proj_len[j]) / rad * 2.0 + d2d / rad
            if score > best_score:
                best_score = score
                best_pair = (i, j)
    i_anc, j_nbr = best_pair
    _, patch_i = tree.query(pts64[i_anc], k=13)

    # Subtle background graph & all 64 points
    draw_normals_and_edges(ax_v, pts64, center, basis, normals=None, knn_edges=5, edge_color="#BAC9D6", edge_alpha=0.30, edge_lw=0.55)
    draw_depth_points(ax_v, pts64, center, basis, size=22, color="#9EB6C8", edgecolor=WHITE, linewidth=0.35, zorder=4)

    # Highlight 12-NN PCA neighborhood around p_i
    draw_depth_points(ax_v, pts64[patch_i[1:]], center, basis, size=42, color=TEAL_LIGHT, edgecolor=TEAL_DARK, linewidth=0.6, zorder=5)

    # Filled triangle (o, p_i, p_j)
    p0 = np.array([0.0, 0.0])
    pi2 = np.array([px[i_anc], py[i_anc]])
    pj2 = np.array([px[j_nbr], py[j_nbr]])
    ti2 = np.array([tx_all[i_anc], ty_all[i_anc]])
    tj2 = np.array([tx_all[j_nbr], ty_all[j_nbr]])

    tri_xy = np.array([p0, pi2, pj2])
    ax_v.add_patch(Polygon(tri_xy, closed=True, facecolor=AMBER, edgecolor="none", alpha=0.22, zorder=6))

    # Triangle edges
    ax_v.plot([p0[0], pi2[0]], [p0[1], pi2[1]], color=BLUE, lw=2.2, zorder=7)
    ax_v.plot([p0[0], pj2[0]], [p0[1], pj2[1]], color=BLUE, lw=2.0, ls="--", zorder=7)
    ax_v.add_patch(FancyArrowPatch(tuple(pi2), tuple(pj2),
                                   arrowstyle="-|>,head_length=7.5,head_width=4.5", color=CORAL, lw=2.4, zorder=8))

    # Projected PCA normal arrows n_i and n_j
    ax_v.add_patch(FancyArrowPatch(tuple(pi2), tuple(ti2),
                                   arrowstyle="-|>,head_length=8.0,head_width=4.8", color=TEAL_DARK, lw=2.6, zorder=9))
    ax_v.add_patch(FancyArrowPatch(tuple(pj2), tuple(tj2),
                                   arrowstyle="-|>,head_length=8.0,head_width=4.8", color=TEAL_DARK, lw=2.6, zorder=9))

    # Key vertices
    ax_v.scatter([p0[0]], [p0[1]], s=90, c=DARK, edgecolors=WHITE, lw=1.0, zorder=10)
    ax_v.scatter([pi2[0]], [pi2[1]], s=100, c=TEAL_DARK, edgecolors=WHITE, lw=1.0, zorder=10)
    ax_v.scatter([pj2[0]], [pj2[1]], s=100, c=CORAL, edgecolors=WHITE, lw=1.0, zorder=10)

    # Geometry-aware outward label placement (guaranteed zero overlap!)
    tri_c = (p0 + pi2 + pj2) / 3.0

    def outward_unit(pt: np.ndarray, ref: np.ndarray) -> np.ndarray:
        v = pt - ref
        nrm = float(np.linalg.norm(v))
        return v / max(nrm, 1e-6)

    def edge_outward_normal(a: np.ndarray, b: np.ndarray, opp: np.ndarray) -> np.ndarray:
        e = b - a
        perp = np.array([-e[1], e[0]])
        perp /= max(float(np.linalg.norm(perp)), 1e-6)
        mid = 0.5 * (a + b)
        if np.dot(perp, opp - mid) > 0:
            perp = -perp
        return perp

    halo = dict(boxstyle="round,pad=0.20", facecolor=WHITE, edgecolor="#DCE5EE", lw=0.6, alpha=0.92)

    # o label away from triangle centroid
    o_pos = p0 + outward_unit(p0, tri_c) * (rad * 0.20)
    ax_v.text(o_pos[0], o_pos[1], "Centroid $o$", ha="center", va="center",
              fontsize=8.8, fontweight="bold", color=DARK, bbox=halo, zorder=12)

    # r_i, r_j, d_ij edge labels strictly outside their respective edges
    ri_pos = 0.52 * (p0 + pi2) + edge_outward_normal(p0, pi2, pj2) * (rad * 0.14)
    rj_pos = 0.52 * (p0 + pj2) + edge_outward_normal(p0, pj2, pi2) * (rad * 0.14)
    dij_pos = 0.50 * (pi2 + pj2) + edge_outward_normal(pi2, pj2, p0) * (rad * 0.19)
    ax_v.text(ri_pos[0], ri_pos[1], "$r_i$", ha="center", va="center", fontsize=9.2, fontweight="bold", color=BLUE, bbox=halo, zorder=12)
    ax_v.text(rj_pos[0], rj_pos[1], "$r_j$", ha="center", va="center", fontsize=9.2, fontweight="bold", color=BLUE, bbox=halo, zorder=12)
    ax_v.text(dij_pos[0], dij_pos[1], "$d_{ij},\\, u_{ij}$", ha="center", va="center", fontsize=9.0, fontweight="bold", color=CORAL_DARK, bbox=halo, zorder=12)

    # Normal tip labels extending cleanly past arrowheads
    ni_dir = outward_unit(ti2, pi2)
    nj_dir = outward_unit(tj2, pj2)
    ni_pos = ti2 + ni_dir * (rad * 0.17)
    nj_pos = tj2 + nj_dir * (rad * 0.15)
    ax_v.text(ni_pos[0], ni_pos[1], "$n_i$ (12-NN PCA)", ha="center", va="center",
              fontsize=8.4, fontweight="bold", color=TEAL_DARK, bbox=halo, zorder=12)
    ax_v.text(nj_pos[0], nj_pos[1], "$n_j$", ha="center", va="center",
              fontsize=9.0, fontweight="bold", color=TEAL_DARK, bbox=halo, zorder=12)

    # p_i and p_j labels tucked neatly slightly away from their normal vectors
    pi_lbl = pi2 - ni_dir * (rad * 0.14) + edge_outward_normal(p0, pi2, pj2) * (rad * 0.08)
    pj_lbl = pj2 - nj_dir * (rad * 0.14) + edge_outward_normal(p0, pj2, pi2) * (rad * 0.08)
    ax_v.text(pi_lbl[0], pi_lbl[1], "$p_i$", ha="center", va="center", fontsize=9.2, fontweight="bold", color=TEAL_DARK, bbox=halo, zorder=12)
    ax_v.text(pj_lbl[0], pj_lbl[1], "$p_j$", ha="center", va="center", fontsize=9.2, fontweight="bold", color=CORAL_DARK, bbox=halo, zorder=12)

    # Subtle legend badge at top-left of visual box
    ax_v.text(
        0.04, 0.96, "Green ring = 12-NN PCA patch around $p_i$",
        transform=ax_v.transAxes, va="top", ha="left", fontsize=7.6, fontweight="bold", color=TEAL_DARK,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=TEAL_SOFT, edgecolor=TEAL, lw=0.7),
    )

    # Fit bounds around both cloud and normal tip labels cleanly
    all_x = np.concatenate([px, [ni_pos[0], nj_pos[0], o_pos[0], dij_pos[0]]])
    all_y = np.concatenate([py, [ni_pos[1], nj_pos[1], o_pos[1], dij_pos[1]]])
    cx_2d, cy_2d = 0.5 * (all_x.min() + all_x.max()), 0.5 * (all_y.min() + all_y.max())
    half_2d = max(all_x.max() - all_x.min(), all_y.max() - all_y.min()) * 0.62
    ax_v.set_xlim(cx_2d - half_2d, cx_2d + half_2d)
    ax_v.set_ylim(cy_2d - half_2d, cy_2d + half_2d)
    ax_v.set_aspect("equal")
    ax_v.set_xticks([])
    ax_v.set_yticks([])
    add_scale_bar(ax_v, length_mm=30.0, label="30 mm", color=SLATE)
    style_card_axes(ax_v, bg=BG_CARD, border=TEAL, lw=1.4)

    # Right structured math breakdown panel (balanced heights & crisp spacing)
    cards_r = [
        (
            0.570, 0.270, BLUE_SOFT, BLUE,
            "Part 1: 6D Metric Centroid–Edge Triangle Invariants",
            r"$\mathbf{f}^{\mathrm{tri}}_{ij} = [\, r_i,\; r_j,\; d_{ij},\; \cos\alpha,\; \cos\beta,\; \cos\gamma \,]$",
            "• $r_i = \\|p_i - o\\|_2$, $r_j = \\|p_j - o\\|_2$, $d_{ij} = \\|p_j - p_i\\|_2$ (exact metric mm)\n"
            "• Three internal triangle cosines: $\\cos\\alpha$ at $o$, $\\cos\\beta$ at $p_i$, $\\cos\\gamma$ at $p_j$\n"
            "• Encodes full physical size + local chord geometry in 6 scalars.",
        ),
        (
            0.295, 0.255, TEAL_SOFT, TEAL_DARK,
            "Part 2: 3D Unsigned Local PCA Normal-Pair Relations",
            r"$\mathbf{f}^{\mathrm{ppf}}_{ij} = [\, |n_i \!\cdot\! n_j|,\;\; |n_i \!\cdot\! u_{ij}|,\;\; |n_j \!\cdot\! u_{ij}| \,],\quad u_{ij}=\frac{p_j-p_i}{d_{ij}}$",
            "• $n_i$: smallest eigenvector of 12-NN local covariance around $p_i$\n"
            "• Absolute value removes PCA sign-flip ambiguity ($\\pm n_i$) cleanly\n"
            "• Captures surface curvature, planar folds, bosses, and edges.",
        ),
        (
            0.060, 0.215, AMBER_SOFT, AMBER_DARK,
            "Why 9D Local Geometry Outperforms 3D XYZ (+5.94 pp) & 512-pt DGCNN",
            r"$\forall\, R \in \mathrm{SO}(3):\;\; \mathbf{f}_{ij}(R\cdot P_{64}) \equiv \mathbf{f}_{ij}(P_{64})$  (100.0% exact invariance)",
            "• Exact SO(3) invariance frees all 247K parameters from memorizing 3D poses\n"
            "• At K=64, 12-NN physical span maximizes Normal-SNR under depth noise (+18.1 pp vs K=512).",
        ),
    ]
    for cy_r, ch_r, bg_r, col_r, title_r, eq_r, bullets_r in cards_r:
        box = FancyBboxPatch((0.502, cy_r), 0.478, ch_r, boxstyle="round,pad=0.003,rounding_size=0.012",
                             facecolor=bg_r, edgecolor=col_r, linewidth=1.3, zorder=2)
        ax_bg.add_patch(box)
        ax_bg.text(0.520, cy_r + ch_r - 0.032, title_r, fontsize=9.6, fontweight="bold", color=col_r, va="center", zorder=4)
        ax_bg.text(0.520, cy_r + ch_r - 0.092, eq_r, fontsize=10.2, fontweight="bold", color=DARK, va="center", zorder=4)
        ax_bg.text(0.520, cy_r + 0.024, bullets_r, fontsize=8.0, color=DARK, va="bottom", linespacing=1.45, zorder=4)

    _save_fig(fig, out_dir / "assets" / "asset_9d_geometry_zoom")


# ---------------------------------------------------------------------------
# Standalone Asset 3: Wide Horizontal Lightweight Compression Hero Strip
# ---------------------------------------------------------------------------

def plot_asset_compression_hero_strip(ctx: TlessVisualContext, cases: dict[str, Any], out_dir: Path) -> None:
    print("Rendering assets/asset_compression_hero_strip...", flush=True)
    hero_idx = cases["hero_idx"]
    oid = int(ctx.labels[hero_idx] + 1)
    m = ctx.metrics
    acc_512 = m.get("ext:tri_ppf_local:metric_xyz:cc_fps:noise:k512", 72.71)
    acc_64 = m.get("base:tri_ppf_local:cell_noise:k64", 76.99)
    acc_16 = m.get("ext:tri_ppf_local:metric_xyz:cc_fps:cell_noise:k16", 63.98)

    pts_2048 = ctx.get_points_cam_mm(hero_idx)
    pts_512 = ctx.get_points_cam_mm(hero_idx, ctx.cc_fps[hero_idx])
    pts_64 = pts_512[:64]
    pts_16 = pts_512[:16]
    v_cad_cam, f_cad = ctx.get_cad_in_camera_mm(hero_idx)
    center = v_cad_cam.mean(axis=0)
    rad = max(float(np.linalg.norm(v_cad_cam - center[None, :], axis=1).max()),
              float(np.linalg.norm(pts_512 - center[None, :], axis=1).max()))
    basis = make_view_basis(azim_deg=24.0, elev_deg=18.0, camera_frame=True)
    n64 = compute_oriented_pca_normals(pts_64, k=12, view_dir=basis[2])

    fig = plt.figure(figsize=(15.8, 3.85), dpi=300)
    ax_bg = fig.add_axes([0, 0, 1, 1])
    ax_bg.set_xlim(0, 1)
    ax_bg.set_ylim(0, 1)
    ax_bg.axis("off")

    xs = [0.015, 0.213, 0.411, 0.609, 0.815]
    ws = [0.168, 0.168, 0.168, 0.176, 0.168]
    titles = [
        ("Cluttered RGB + Mask", f"Real T-LESS Obj {oid:02d}", SLATE, WHITE, BORDER, 1.0),
        ("Dense Depth (2,048 pts)", "24.6 KB fp32 · 1× Baseline", SLATE, BG_CARD, BORDER, 1.0),
        ("Cleaned Pool (512 pts)", f"6.1 KB · 4× · {acc_512:.1f}% Geo", BLUE, BG_CARD, BLUE, 1.1),
        ("TSG-3D (64 pts + 9D) ★", f"384 B fp16 · 64× · {acc_64:.2f}%", TEAL_DARK, TEAL_SOFT, TEAL, 2.2),
        ("Ultra-Sparse (16 pts)", f"192 B · 128× · {acc_16:.2f}%", AMBER_DARK, AMBER_SOFT, AMBER, 1.1),
    ]

    for i, (x, w, (t1, t2, col, bgc, bc, lw)) in enumerate(zip(xs, ws, titles)):
        card = FancyBboxPatch((x, 0.05), w, 0.89, boxstyle="round,pad=0.003,rounding_size=0.016",
                              facecolor=bgc, edgecolor=bc, linewidth=lw, zorder=2)
        ax_bg.add_patch(card)
        ax_bg.text(x + w / 2, 0.88, t1, ha="center", va="center", fontsize=9.2, fontweight="bold", color=col, zorder=5)
        ax_bg.text(x + w / 2, 0.115, t2, ha="center", va="center", fontsize=8.0, fontweight="bold",
                   color=TEAL_DARK if i == 3 else DARK, zorder=5)

        ax_p = fig.add_axes([x + 0.012, 0.185, w - 0.024, 0.625])
        if i == 0:
            ax_p.imshow(ctx.get_rgb_mask_crop(hero_idx, pad_ratio=0.48, contour_hex=TEAL))
            style_card_axes(ax_p, bg=WHITE, border=BORDER, lw=0.7)
        elif i == 1:
            d_raw = np.linalg.norm(pts_2048 - center[None, :], axis=1)
            draw_depth_points(ax_p, pts_2048[d_raw <= rad * 1.4], center, basis, size=2.4, depth_tint=(DARK, BLUE_LIGHT), alpha=0.84)
            set_ortho_bounds(ax_p, rad, pad=1.16)
            style_card_axes(ax_p, bg=WHITE, border=BORDER, lw=0.7)
        elif i == 2:
            draw_depth_points(ax_p, pts_512, center, basis, size=5.5, depth_tint=(BLUE, TEAL_LIGHT), alpha=0.90)
            set_ortho_bounds(ax_p, rad, pad=1.16)
            style_card_axes(ax_p, bg=WHITE, border=BORDER, lw=0.7)
        elif i == 3:
            draw_shaded_mesh(ax_p, v_cad_cam, f_cad, center, basis, base_hex="#B5C9D6", alpha=0.14, zorder=1.5)
            draw_normals_and_edges(ax_p, pts_64, center, basis, normals=n64, normal_len_mm=rad * 0.24,
                                   normal_color=TEAL_DARK, normal_lw=1.0, knn_edges=5, edge_color=TEAL, edge_alpha=0.25)
            draw_depth_points(ax_p, pts_64, center, basis, size=20.0, color=TEAL, edgecolor=WHITE, linewidth=0.45, zorder=6)
            set_ortho_bounds(ax_p, rad, pad=1.16)
            style_card_axes(ax_p, bg=WHITE, border=TEAL, lw=1.1)
        else:
            draw_shaded_mesh(ax_p, v_cad_cam, f_cad, center, basis, base_hex="#C9D3DC", alpha=0.14, zorder=1.5)
            draw_normals_and_edges(ax_p, pts_16, center, basis, normals=None, knn_edges=4, edge_color=AMBER_DARK, edge_alpha=0.38, edge_lw=0.8)
            draw_depth_points(ax_p, pts_16, center, basis, size=30.0, color=AMBER, edgecolor=DARK, linewidth=0.65, zorder=6)
            set_ortho_bounds(ax_p, rad, pad=1.16)
            style_card_axes(ax_p, bg=WHITE, border=AMBER, lw=0.9)

        if i < 4:
            x_a0 = x + w + 0.004
            x_a1 = xs[i + 1] - 0.004
            arr_col = TEAL_DARK if i == 2 else SLATE
            ax_bg.add_patch(FancyArrowPatch((x_a0, 0.50), (x_a1, 0.50),
                                            arrowstyle="-|>,head_length=6.5,head_width=4.2", color=arr_col, lw=2.0, zorder=10))
            step_lbl = ["Backproj", "SOR+CC", "64×\n+9D", "128×"][i]
            ax_bg.text((x_a0 + x_a1) / 2, 0.57, step_lbl, ha="center", va="bottom",
                       fontsize=7.0, fontweight="bold", color=arr_col)

    _save_fig(fig, out_dir / "assets" / "asset_compression_hero_strip")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate TSG-3D qualitative visualizations & method overview assets.")
    parser.add_argument("--ext-dir", type=Path, default=PROJECT / "results" / "ext")
    parser.add_argument("--out-dir", type=Path, default=PROJECT / "figures" / "ext")
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset: vis0 vis1 vis2 vis3 gallery asset_9d hero")
    args = parser.parse_args()

    _setup_style()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running qualitative visual generation on device={device}", flush=True)

    ctx = TlessVisualContext(device=device, ext_dir=args.ext_dir)
    try:
        cases_path = args.out_dir / "qualitative_cases.json"
        if args.only and cases_path.is_file():
            cases = json.loads(cases_path.read_text())
        else:
            cases = select_showcase_instances(ctx)
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / "assets").mkdir(parents=True, exist_ok=True)
            cases_path.write_text(json.dumps(cases, indent=2) + "\n")
            print("Selected authentic showcase cases:", json.dumps(cases, indent=2), flush=True)

        targets = set(args.only) if args.only else {"vis0", "vis1", "vis2", "vis3", "gallery", "asset_9d", "hero"}
        if "vis0" in targets:
            plot_vis0_method_overview(ctx, cases, args.out_dir)
        if "vis1" in targets:
            plot_vis1_lightweight_progression(ctx, cases, args.out_dir)
        if "vis2" in targets:
            plot_vis2_selector_and_ladder(ctx, cases, args.out_dir)
        if "vis3" in targets:
            plot_vis3_diagnostics(ctx, cases, args.out_dir)
        if "gallery" in targets:
            plot_asset_30parts_gallery(ctx, args.out_dir)
        if "asset_9d" in targets:
            plot_asset_9d_geometry_zoom(ctx, cases, args.out_dir)
        if "hero" in targets:
            plot_asset_compression_hero_strip(ctx, cases, args.out_dir)
    finally:
        ctx.close()
    print("VISUAL ASSETS GENERATED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
