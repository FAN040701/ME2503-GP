"""Ext sidecar data preparation: 2D-FPS rays, selector ablations, BOP test poses,
and T-LESS 30 CAD millimeter surface clouds (pure NumPy/SciPy, zero extra deps).

Strictly additive: writes only under `data/processed/{split}/ext/` and
`data/cad_models/`, leaving all original `ME2503-GP` arrays untouched.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import os
import struct
import zipfile
from pathlib import Path
from typing import Tuple

import numpy as np
import requests

from me2503_gp.config import BASE
from me2503_gp.ext.selectors import (
    extract_uv_rays,
    fps_2d_order,
    random_order,
    raw_fps_order,
    sor_fps_order,
)

BOP_REV = "5fd309a04476a842d93abfb584fba9ee7caecdf1"
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
CAD_URL = f"{HF_ENDPOINT}/datasets/bop-benchmark/tless/resolve/{BOP_REV}/tless_models.zip"


def _pad_idx(idx: np.ndarray, k: int = 512) -> np.ndarray:
    if len(idx) >= k:
        return idx[:k].astype(np.int16)
    out = np.empty(k, dtype=np.int16)
    out[: len(idx)] = idx
    out[len(idx) :] = idx[np.arange(k - len(idx)) % len(idx)]
    return out


def _process_one_instance(job: Tuple[int, np.ndarray, np.ndarray, str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    _, xyz_valid, centroid_mm, ident = job
    n = len(xyz_valid)
    uv = extract_uv_rays(xyz_valid, centroid_mm)
    uv_padded = np.zeros((2048, 2), dtype=np.float32)
    uv_padded[:n] = uv

    idx_2dfps = _pad_idx(fps_2d_order(uv, 512), 512)
    idx_rand = _pad_idx(random_order(n, 512, ident), 512)
    idx_raw_fps = _pad_idx(raw_fps_order(xyz_valid, 512), 512)
    idx_sor_fps = _pad_idx(sor_fps_order(xyz_valid, 512), 512)
    return uv_padded, idx_2dfps, idx_rand, idx_raw_fps, idx_sor_fps


def build_split_sidecars(split: str, workers: int = 8) -> None:
    folder = BASE / "processed" / split
    ext_dir = folder / "ext"
    ext_dir.mkdir(parents=True, exist_ok=True)
    marker = ext_dir / "summary.json"
    if marker.exists():
        print(json.dumps({"split": split, "status": "already_exists", "path": str(ext_dir)}), flush=True)
        return

    xyz = np.load(folder / "xyz.npy", mmap_mode="r")
    counts = np.load(folder / "counts.npy")
    meta = json.loads((folder / "instances.json").read_text())
    assert len(meta) == len(counts) == len(xyz), f"Length mismatch on {split}"

    jobs = []
    visib = np.empty(len(meta), dtype=np.float32)
    elev = np.full(len(meta), np.nan, dtype=np.float32)
    centroids = np.empty((len(meta), 3), dtype=np.float32)
    for i, m in enumerate(meta):
        n = int(counts[i])
        c_mm = np.asarray(m["centroid_mm"], dtype=np.float32)
        centroids[i] = c_mm
        visib[i] = float(m.get("visibility", np.nan))
        if m.get("elevation") is not None:
            elev[i] = float(m["elevation"])
        ident = f"{m['kind']}/{m['sequence']}/{m['image_id']}/{m['instance']}"
        jobs.append((i, np.array(xyz[i, :n], copy=True), c_mm, ident))

    # Warm up numba JIT in main process before fork/pool
    if jobs:
        _ = fps_2d_order(extract_uv_rays(jobs[0][1], jobs[0][2]), 16)

    with cf.ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_process_one_instance, jobs, chunksize=32))

    uv_all = np.stack([r[0] for r in results], axis=0)
    uv_2dfps = np.stack([r[1] for r in results], axis=0)
    rand_idx = np.stack([r[2] for r in results], axis=0)
    raw_fps = np.stack([r[3] for r in results], axis=0)
    sor_fps = np.stack([r[4] for r in results], axis=0)

    for name, arr in [
        ("uv_rays.npy", uv_all),
        ("uv_2dfps.npy", uv_2dfps),
        ("rand_idx.npy", rand_idx),
        ("raw_fps.npy", raw_fps),
        ("sor_fps.npy", sor_fps),
        ("visib_fract.npy", visib),
        ("elevation.npy", elev),
        ("centroids_mm.npy", centroids),
    ]:
        tmp = ext_dir / (name + ".tmp.npy")
        np.save(tmp, arr)
        os.replace(tmp, ext_dir / name)

    summary = {
        "split": split,
        "instances": len(meta),
        "visib_quantiles": np.nanquantile(visib, [0.0, 0.25, 0.5, 0.75, 1.0]).tolist(),
    }
    marker.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def extract_test_poses() -> None:
    """Extract exact BOP ground-truth 6D poses (cam_R_m2c, cam_t_m2c) for test split."""
    folder = BASE / "processed" / "test"
    ext_dir = folder / "ext"
    ext_dir.mkdir(parents=True, exist_ok=True)
    out_r = ext_dir / "pose_R.npy"
    out_t = ext_dir / "pose_t_mm.npy"
    if out_r.exists() and out_t.exists():
        print(json.dumps({"test_poses": "already_exists"}), flush=True)
        return

    archive = BASE / "raw" / "tless_test_primesense_bop19.zip"
    if not archive.is_file():
        raise FileNotFoundError(f"Missing BOP test archive: {archive}")

    meta = json.loads((folder / "instances.json").read_text())
    needed_seqs = sorted({int(m["sequence"]) for m in meta})

    gt_by_seq = {}
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        for seq in needed_seqs:
            prefix = f"test_primesense/{seq:06d}"
            if f"{prefix}/scene_gt.json" not in names:
                prefix = f"test/{seq:06d}"
            gt_by_seq[seq] = json.loads(z.read(f"{prefix}/scene_gt.json"))

    R = np.empty((len(meta), 3, 3), dtype=np.float32)
    t = np.empty((len(meta), 3), dtype=np.float32)
    for i, m in enumerate(meta):
        entry = gt_by_seq[int(m["sequence"])][str(int(m["image_id"]))][int(m["instance"])]
        assert int(entry["obj_id"]) - 1 == int(m["label"]), "Object ID mismatch vs scene_gt.json"
        R[i] = np.asarray(entry["cam_R_m2c"], dtype=np.float32).reshape(3, 3)
        t[i] = np.asarray(entry["cam_t_m2c"], dtype=np.float32).reshape(3)

    np.save(out_r, R)
    np.save(out_t, t)
    print(json.dumps({"test_poses": "extracted", "instances": len(meta)}), flush=True)


def _read_ply_mesh(raw_bytes: bytes) -> Tuple[np.ndarray, np.ndarray]:
    """Minimal pure-NumPy PLY mesh reader (supports ASCII and binary_little_endian)."""
    f = io.BytesIO(raw_bytes)
    fmt = None
    n_verts = 0
    n_faces = 0
    section = None
    vert_props = []
    face_list_types = ("uchar", "int")

    type_map = {
        "char": "i1", "int8": "i1",
        "uchar": "u1", "uint8": "u1",
        "short": "i2", "int16": "i2",
        "ushort": "u2", "uint16": "u2",
        "int": "i4", "int32": "i4",
        "uint": "u4", "uint32": "u4",
        "float": "f4", "float32": "f4",
        "double": "f8", "float64": "f8",
    }

    while True:
        line = f.readline().decode("ascii").strip()
        if line == "end_header":
            break
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            section = parts[1]
            if section == "vertex":
                n_verts = int(parts[2])
            elif section == "face":
                n_faces = int(parts[2])
        elif parts[0] == "property":
            if section == "vertex" and parts[1] != "list":
                vert_props.append((parts[2], type_map[parts[1]]))
            elif section == "face" and parts[1] == "list":
                face_list_types = (type_map[parts[2]], type_map[parts[3]])

    if fmt == "ascii":
        verts = np.empty((n_verts, 3), dtype=np.float32)
        names = [p[0] for p in vert_props]
        ix, iy, iz = names.index("x"), names.index("y"), names.index("z")
        for i in range(n_verts):
            vals = f.readline().decode("ascii").split()
            verts[i] = (float(vals[ix]), float(vals[iy]), float(vals[iz]))
        faces_list = []
        for _ in range(n_faces):
            vals = [int(v) for v in f.readline().decode("ascii").split()]
            k = vals[0]
            for j in range(1, k - 1):
                faces_list.append((vals[1], vals[1 + j], vals[2 + j]))
        return verts, np.asarray(faces_list, dtype=np.int32)

    if fmt != "binary_little_endian":
        raise ValueError(f"Unsupported PLY format: {fmt}")

    v_dtype = np.dtype([(name, "<" + dt) for name, dt in vert_props])
    v_arr = np.frombuffer(f.read(n_verts * v_dtype.itemsize), dtype=v_dtype)
    verts = np.stack([v_arr["x"], v_arr["y"], v_arr["z"]], axis=1).astype(np.float32)

    cnt_dt = np.dtype("<" + face_list_types[0])
    idx_dt = np.dtype("<" + face_list_types[1])
    rem = f.read()
    pos = 0
    faces_list = []
    c_sz = cnt_dt.itemsize
    i_sz = idx_dt.itemsize
    # Fast path for pure triangle meshes (all count == 3)
    tri_record_size = c_sz + 3 * i_sz
    if len(rem) == n_faces * tri_record_size:
        rec_dt = np.dtype([("cnt", cnt_dt), ("idx", idx_dt, (3,))])
        f_arr = np.frombuffer(rem, dtype=rec_dt)
        if np.all(f_arr["cnt"] == 3):
            return verts, f_arr["idx"].astype(np.int32)

    for _ in range(n_faces):
        k = int(np.frombuffer(rem, dtype=cnt_dt, count=1, offset=pos)[0])
        pos += c_sz
        idxs = np.frombuffer(rem, dtype=idx_dt, count=k, offset=pos)
        pos += k * i_sz
        for j in range(1, k - 1):
            faces_list.append((int(idxs[0]), int(idxs[j]), int(idxs[j + 1])))
    return verts, np.asarray(faces_list, dtype=np.int32)


def _sample_mesh_surface(verts: np.ndarray, faces: np.ndarray, n_samples: int, seed: int) -> np.ndarray:
    """Area-weighted uniform surface sampling on triangle mesh."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    probs = areas / np.maximum(areas.sum(), 1e-12)
    rng = np.random.default_rng(seed)
    tri_idx = rng.choice(len(faces), size=n_samples, replace=True, p=probs)
    r1 = np.sqrt(rng.random(n_samples, dtype=np.float64))[:, None]
    r2 = rng.random(n_samples, dtype=np.float64)[:, None]
    pts = (1.0 - r1) * v0[tri_idx] + (r1 * (1.0 - r2)) * v1[tri_idx] + (r1 * r2) * v2[tri_idx]
    return pts.astype(np.float32)


def prepare_tless_cad_surfaces(n_samples: int = 8192) -> None:
    """Download BOP tless_models.zip (~30MB) and sample 30 CAD surfaces in mm."""
    cad_dir = BASE / "cad_models"
    cad_dir.mkdir(parents=True, exist_ok=True)
    out_npy = cad_dir / f"cad_surfaces_{n_samples}_mm.npy"
    if out_npy.exists():
        print(json.dumps({"cad_surfaces": "already_exists", "path": str(out_npy)}), flush=True)
        return

    zip_path = BASE / "raw" / "tless_models.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if not zip_path.is_file():
        print(f"Downloading {CAD_URL} -> {zip_path} ...", flush=True)
        with requests.get(CAD_URL, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            tmp = zip_path.with_suffix(".zip.part")
            with tmp.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
            os.replace(tmp, zip_path)

    surfaces = np.empty((30, n_samples, 3), dtype=np.float32)
    bboxes = []
    with zipfile.ZipFile(zip_path) as z:
        names = set(z.namelist())
        # Prefer models_cad (exact CAD), fallback to models_reconst
        prefix = "models_cad" if "models_cad/obj_000001.ply" in names else (
            "tless_models/models_cad" if "tless_models/models_cad/obj_000001.ply" in names else None
        )
        if prefix is None:
            cand = [n for n in names if n.endswith("obj_000001.ply")]
            if not cand:
                raise RuntimeError(f"Could not find obj_000001.ply in {zip_path}")
            prefix = str(Path(cand[0]).parent)
        for obj_id in range(1, 31):
            ply_name = f"{prefix}/obj_{obj_id:06d}.ply"
            raw_ply = z.read(ply_name)
            try:
                import trimesh
                mesh = trimesh.load(io.BytesIO(raw_ply), file_type="ply", force="mesh")
                verts = np.asarray(mesh.vertices, dtype=np.float32)
                faces = np.asarray(mesh.faces, dtype=np.int32)
            except Exception:
                verts, faces = _read_ply_mesh(raw_ply)
            pts = _sample_mesh_surface(verts, faces, n_samples=n_samples, seed=202600 + obj_id)
            surfaces[obj_id - 1] = pts
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            bboxes.append({"obj_id": obj_id, "extent_mm": (hi - lo).tolist(), "n_verts": len(verts), "n_faces": len(faces)})

    np.save(out_npy, surfaces)
    (cad_dir / "cad_summary.json").write_text(
        json.dumps({"source": CAD_URL, "n_samples": n_samples, "prefix": prefix, "objects": bboxes}, indent=2) + "\n"
    )
    print(json.dumps({"cad_surfaces": "created", "shape": list(surfaces.shape), "prefix": prefix}), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare TSG-3D sidecar data on T-LESS.")
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--skip-cad", action="store_true")
    p.add_argument("--skip-poses", action="store_true")
    args = p.parse_args()

    for sp in args.splits:
        build_split_sidecars(sp, workers=args.workers)
    if not args.skip_poses:
        extract_test_poses()
    if not args.skip_cad:
        prepare_tless_cad_surfaces(n_samples=8192)


if __name__ == "__main__":
    main()
