"""Generate the study's statistical-outlier + component + FPS selectors."""
import argparse
import concurrent.futures as cf
import json
import os
import numpy as np
from scipy.spatial import cKDTree
from .components import keep_components
from .config import BASE
from .prepare import fps_order

def select_one(p):
    distance, _ = cKDTree(p).query(p, k=17, workers=1)
    density = distance[:, 1:].mean(1)
    inliers = np.flatnonzero(density <= density.mean() + 2 * density.std())
    if len(inliers) < 512:
        inliers = np.arange(len(p))
    keep, stats = keep_components(p, inliers)
    indices = keep[fps_order(p[keep], 512)].astype(np.int16)
    full = np.full(2048, -1, np.int16)
    full[:len(keep)] = keep
    return indices, full, stats

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=['train','val','test'], required=True)
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    folder = BASE / 'processed' / a.split
    xyz = np.load(folder/'xyz.npy', mmap_mode='r')
    counts = np.load(folder/'counts.npy')
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        out = list(pool.map(select_one, (x[:n] for x,n in zip(xyz,counts)), chunksize=16))
    for name, values in [('cc_fps', [r[0] for r in out]), ('cc_full', [r[1] for r in out])]:
        tmp = folder / (name + '.tmp.npy')
        np.save(tmp, np.stack(values))
        os.replace(tmp, folder/(name+'.npy'))
    (folder/'cc_statistics.json').write_text(json.dumps([r[2] for r in out]))
    print(json.dumps({'split':a.split, 'instances':len(out), 'selected_points':512}))

if __name__ == '__main__':
    main()
