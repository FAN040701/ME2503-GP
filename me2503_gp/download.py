"""Pinned, SHA256-verified and resumable T-LESS BOP archive download."""
import argparse
import shutil
import concurrent.futures as cf
import hashlib
import json
import os
import time
from pathlib import Path

import requests

from .config import BASE
ROOT = BASE / 'raw'
REV = '5fd309a04476a842d93abfb584fba9ee7caecdf1'
FILES = ['tless_train_primesense.zip',
         'tless_test_primesense_bop19.zip']
CHUNK = 8 * 1024 * 1024
CDN_URLS = {}


def get_part(job):
    name, size, idx = job
    start, end = idx * CHUNK, min(size, (idx + 1) * CHUNK) - 1
    dest = ROOT / (name + '.parts') / f'{idx:05d}.part'
    dest.parent.mkdir(exist_ok=True)
    expected = end - start + 1
    if dest.exists() and dest.stat().st_size == expected:
        return name, idx, expected
    for attempt in range(12):
        have = dest.stat().st_size if dest.exists() else 0
        if have > expected:
            raise RuntimeError('Oversized partial download')
        url = CDN_URLS[name]
        try:
            session = requests.Session()
            session.trust_env = os.environ.get('ME2503_DIRECT_CDN') != '1'
            with session.get(url, headers={'Range': f'bytes={start+have}-{end}',
                                            'Accept-Encoding': 'identity'},
                              timeout=(20, 60), stream=True) as r:
                r.raise_for_status()
                if r.status_code != 206 or r.headers.get('Content-Range') != f'bytes {start+have}-{end}/{size}':
                    raise RuntimeError('Unexpected Content-Range')
                with dest.open('ab') as f:
                    for data in r.iter_content(1024 * 1024):
                        f.write(data)
            if dest.stat().st_size != expected:
                raise RuntimeError('Incomplete range')
            return name, idx, expected
        except Exception as e:
            print(json.dumps({'file': name, 'part': idx, 'retry': attempt,
                              'error_type': type(e).__name__}), flush=True)
            time.sleep(min(1 + attempt, 8))
    raise RuntimeError(f'Failed download {name} part {idx}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--manifest-only', action='store_true')
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    r = requests.get(f'https://huggingface.co/api/datasets/bop-benchmark/tless/tree/{REV}', timeout=30)
    r.raise_for_status()
    files = {f['path']: f for f in r.json() if f['path'] in FILES}
    (ROOT / 'source_manifest.json').write_text(json.dumps({'revision': REV, 'files': files}, indent=2))
    if args.manifest_only:
        print(json.dumps({'revision':REV, 'files':{n:{'bytes':f['size'],'sha256':f['lfs']['oid']} for n,f in files.items()}},indent=2))
        return
    if set(files) != set(FILES):
        raise RuntimeError('Incomplete remote manifest')
    for name in FILES:
        archive = ROOT / name
        marker = ROOT / (name + '.verified.json')
        if marker.exists():
            digest = hashlib.sha256()
            if archive.exists():
                with archive.open('rb') as source:
                    while chunk := source.read(CHUNK): digest.update(chunk)
            if not archive.exists() or archive.stat().st_size != files[name]['size'] or digest.hexdigest() != files[name]['lfs']['oid']:
                raise RuntimeError('Previously verified archive is missing or changed: ' + name)
    start = time.monotonic()
    jobs = [(name, files[name]['size'], i) for name in FILES
            if not (ROOT / (name + '.verified.json')).exists()
            for i in range((files[name]['size'] + CHUNK - 1) // CHUNK)]
    for name in FILES:
        if not any(job[0] == name for job in jobs):
            continue
        # Resolve the public file; signed redirect URLs remain in memory.
        # Transfers honor the proxy environment by default.
        url = f'https://huggingface.co/datasets/bop-benchmark/tless/resolve/{REV}/{name}'
        with requests.get(url, headers={'Range': 'bytes=0-0'}, stream=True, timeout=30) as response:
            response.raise_for_status()
            CDN_URLS[name] = response.url
    done = 0
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name, idx, size in pool.map(get_part, jobs):
            done += size
            print(json.dumps({'downloaded_mib': round(done / 2**20, 1),
                              'seconds': round(time.monotonic()-start, 1),
                              'last_file': name, 'last_part': idx}), flush=True)
    for name in FILES:
        if (ROOT / (name + '.verified.json')).exists():
            continue
        size = files[name]['size']
        digest = hashlib.sha256()
        tmp = ROOT / (name + '.assembling')
        with tmp.open('wb') as out:
            for idx in range((size + CHUNK - 1) // CHUNK):
                with (ROOT / (name + '.parts') / f'{idx:05d}.part').open('rb') as src:
                    while data := src.read(8 * 1024 * 1024):
                        out.write(data)
                        digest.update(data)
        if tmp.stat().st_size != size or digest.hexdigest() != files[name]['lfs']['oid']:
            raise RuntimeError(f'Archive verification failed: {name}')
        os.replace(tmp, ROOT / name)
        record = {'file': name, 'bytes': size, 'sha256': digest.hexdigest(), 'revision': REV}
        (ROOT / (name + '.verified.json')).write_text(json.dumps(record, indent=2))
        print(json.dumps({'verified': record}), flush=True)
        shutil.rmtree(ROOT / (name + '.parts'))


if __name__ == '__main__':
    main()
