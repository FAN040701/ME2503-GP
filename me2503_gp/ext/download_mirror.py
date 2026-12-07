"""Mirror-aware, SHA256-verified T-LESS BOP downloader for mainland clusters.

Downloads the exact pinned revision `5fd309a04476a842d93abfb584fba9ee7caecdf1`
via `HF_ENDPOINT` (default: `https://hf-mirror.com`) and verifies the exact
published byte sizes & SHA256 checksums from `docs/data.md`, writing the same
`.verified.json` markers expected by `me2503_gp.prepare`. Also fetches
`tless_models.zip` (~30 MB) for the 30-CAD geometric compatibility audit.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import requests

from me2503_gp.config import BASE

REV = "5fd309a04476a842d93abfb584fba9ee7caecdf1"
EXPECTED = {
    "tless_train_primesense.zip": {
        "bytes": 2486152818,
        "sha256": "7262fdf0e9de09cf5d051ca108d860c7c5fd563ee58496751e970458c6897ba1",
    },
    "tless_test_primesense_bop19.zip": {
        "bytes": 825276992,
        "sha256": "1a18f6bbfb5ac4ced8529f7a35225adfed88c0f62ef38067933e2b541ef1d00b",
    },
}
CAD_FILE = "tless_models.zip"
CHUNK = 16 * 1024 * 1024


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while buf := fh.read(8 * 1024 * 1024):
            h.update(buf)
    return h.hexdigest()


def _download_chunked(url: str, dest: Path, expected_size: int | None, workers: int) -> None:
    # Probe size & Range support
    head = requests.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=30)
    head.raise_for_status()
    final_url = head.url
    cr = head.headers.get("Content-Range", "")
    size = expected_size
    if size is None and "/" in cr:
        size = int(cr.rsplit("/", 1)[1])
    head.close()

    if size is None or head.status_code != 206:
        # Fallback single-stream resumable download
        tmp = dest.with_suffix(dest.suffix + ".part")
        with requests.get(final_url, stream=True, timeout=(20, 120)) as r:
            r.raise_for_status()
            with tmp.open("wb") as fh:
                for blk in r.iter_content(1024 * 1024):
                    if blk:
                        fh.write(blk)
        os.replace(tmp, dest)
        return

    parts_dir = dest.parent / (dest.name + ".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    n_parts = (size + CHUNK - 1) // CHUNK

    def fetch_part(idx: int) -> int:
        start = idx * CHUNK
        end = min(size, (idx + 1) * CHUNK) - 1
        exp = end - start + 1
        pfile = parts_dir / f"{idx:05d}.part"
        if pfile.exists() and pfile.stat().st_size == exp:
            return exp
        for attempt in range(10):
            have = pfile.stat().st_size if pfile.exists() else 0
            if have > exp:
                pfile.unlink()
                have = 0
            try:
                with requests.get(
                    final_url,
                    headers={"Range": f"bytes={start + have}-{end}", "Accept-Encoding": "identity"},
                    stream=True,
                    timeout=(20, 90),
                ) as r:
                    r.raise_for_status()
                    if r.status_code != 206:
                        raise RuntimeError(f"Expected 206, got {r.status_code}")
                    with pfile.open("ab") as fh:
                        for blk in r.iter_content(1024 * 1024):
                            if blk:
                                fh.write(blk)
                if pfile.stat().st_size == exp:
                    return exp
            except Exception as e:
                print(json.dumps({"file": dest.name, "part": idx, "retry": attempt, "err": type(e).__name__}), flush=True)
                time.sleep(min(1 + attempt, 8))
        raise RuntimeError(f"Failed part {idx} of {dest.name}")

    t0 = time.monotonic()
    done = 0
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for i, got in enumerate(pool.map(fetch_part, range(n_parts)), 1):
            done += got
            if i % 10 == 0 or i == n_parts:
                print(
                    json.dumps(
                        {
                            "file": dest.name,
                            "downloaded_mib": round(done / 2**20, 1),
                            "total_mib": round(size / 2**20, 1),
                            "seconds": round(time.monotonic() - t0, 1),
                        }
                    ),
                    flush=True,
                )

    tmp = dest.with_suffix(dest.suffix + ".assembling")
    with tmp.open("wb") as out:
        for idx in range(n_parts):
            with (parts_dir / f"{idx:05d}.part").open("rb") as src:
                shutil.copyfileobj(src, out, length=8 * 1024 * 1024)
    os.replace(tmp, dest)
    shutil.rmtree(parts_dir, ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Mirror-aware T-LESS BOP archive downloader.")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    args = p.parse_args()

    endpoint = args.endpoint.rstrip("/")
    raw_dir = BASE / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for name, spec in EXPECTED.items():
        archive = raw_dir / name
        marker = raw_dir / (name + ".verified.json")
        if marker.exists() and archive.exists() and archive.stat().st_size == spec["bytes"]:
            print(json.dumps({"file": name, "status": "already_verified"}), flush=True)
            continue
        url = f"{endpoint}/datasets/bop-benchmark/tless/resolve/{REV}/{name}"
        print(f"Downloading {name} from {url} ...", flush=True)
        _download_chunked(url, archive, spec["bytes"], workers=args.workers)
        digest = _sha256(archive)
        if archive.stat().st_size != spec["bytes"] or digest != spec["sha256"]:
            raise RuntimeError(f"Checksum mismatch for {name}: got {digest} size {archive.stat().st_size}")
        record = {"file": name, "bytes": spec["bytes"], "sha256": digest, "revision": REV, "endpoint": endpoint}
        marker.write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps({"verified": record}), flush=True)

    # Also fetch tless_models.zip (~30MB)
    cad_zip = raw_dir / CAD_FILE
    if not cad_zip.is_file():
        cad_url = f"{endpoint}/datasets/bop-benchmark/tless/resolve/{REV}/{CAD_FILE}"
        print(f"Downloading {CAD_FILE} from {cad_url} ...", flush=True)
        _download_chunked(cad_url, cad_zip, None, workers=4)
        print(json.dumps({"downloaded": CAD_FILE, "bytes": cad_zip.stat().st_size}), flush=True)


if __name__ == "__main__":
    main()
