"""Prepare observed XYZ only, from CRC-checked BOP depth and visible masks."""
import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import os
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
from numba import njit

from .config import BASE as ROOT
PROJECT = Path(__file__).resolve().parents[1]


@njit(cache=True)
def fps_order(points, k=512):
    n = len(points)
    result = np.empty(k, np.int32)
    dist = np.full(n, np.float32(1e30))
    selected = np.zeros(n, np.bool_)
    far = 0
    far_norm = -1.
    for i in range(n):
        norm = points[i,0]**2 + points[i,1]**2 + points[i,2]**2
        if norm > far_norm:
            far_norm, far = norm, i
    for j in range(k):
        result[j] = far
        selected[far] = True
        nxt, best = 0, -1.
        for i in range(n):
            d = ((points[i,0]-points[far,0])**2 + (points[i,1]-points[far,1])**2
                 + (points[i,2]-points[far,2])**2)
            if d < dist[i]:
                dist[i] = d
            if not selected[i] and dist[i] > best:
                best, nxt = dist[i], i
        far = nxt
    return result


def spatial_groups(points):
    lo, hi = points.min(0), points.max(0)
    grid = np.floor((points-lo)/np.maximum(hi-lo,1e-8)*1023).astype(np.uint32)
    codes = np.zeros(len(points),np.uint32)
    for bit in range(10):
        for axis in range(3):
            codes |= ((grid[:,axis] >> bit) & 1) << (3*bit+axis)
    order = np.argsort(codes,kind='stable')
    out = np.full(2048,-1,np.int16)
    out[:len(order)] = order
    return out.reshape(128,16)


def decode(z, name):
    a = cv2.imdecode(np.frombuffer(z.read(name),np.uint8),cv2.IMREAD_UNCHANGED)
    if a is None:
        raise ValueError('Image decoding failed: '+name)
    return a


def process_sequence(job):
    kind, seq, archive = job
    cv2.setNumThreads(1)
    out = ROOT/'processed'/'sequences'/f'{kind}_{seq:06d}.npz'
    if out.exists() and out.with_suffix('.json').exists():
        return json.loads(out.with_suffix('.json').read_text())
    prefix = ('train_primesense' if kind=='train' else 'test_primesense')+f'/{seq:06d}'
    with zipfile.ZipFile(archive) as z:
        names=set(z.namelist())
        if f'{prefix}/scene_camera.json' not in names and kind=='test':
            prefix=f'test/{seq:06d}'
        camera=json.loads(z.read(f'{prefix}/scene_camera.json'))
        gt=json.loads(z.read(f'{prefix}/scene_gt.json'))
        info=json.loads(z.read(f'{prefix}/scene_gt_info.json'))
        rows=[]; excluded=[]
        for image_id in sorted(map(int,camera)):
            if kind=='train' and image_id%3:
                continue
            im=f'{image_id:06d}'
            if f'{prefix}/depth/{im}.png' not in names:
                continue
            c=camera[str(image_id)]
            depth=decode(z,f'{prefix}/depth/{im}.png').astype(np.float32)*c['depth_scale']
            K=np.asarray(c['cam_K'],dtype=np.float32).reshape(3,3)
            for inst, target in enumerate(gt[str(image_id)]):
                mask=decode(z,f'{prefix}/mask_visib/{im}_{inst:06d}.png')>0
                v,u=np.nonzero(mask & np.isfinite(depth) & (depth>0))
                before_filter=len(u)
                if before_filter:
                    values=depth[v,u]
                    keep=np.abs(values-np.median(values))<=325.734
                    u,v=u[keep],v[keep]
                count=len(u)
                meta={'kind':kind,'sequence':seq,'image_id':image_id,'instance':inst,
                      'label':target['obj_id']-1,'valid_depth_points':count,
                      'valid_depth_before_filter':before_filter,'removed_depth_outliers':before_filter-count,
                      'visibility':info[str(image_id)][inst]['visib_fract'],
                      'capture_group':image_id//72,
                      'elevation':c.get('elev'), 'capture_mode':c.get('mode')}
                if count<512:
                    excluded.append(meta);continue
                seed=int.from_bytes(hashlib.sha256(f'{kind}/{seq}/{image_id}/{inst}'.encode()).digest()[:8],'little')
                pick=np.random.default_rng(seed).permutation(count)[:2048]
                u,v=u[pick],v[pick]
                zz=depth[v,u]
                xyz=np.stack(((u-K[0,2])*zz/K[0,0],(v-K[1,2])*zz/K[1,1],zz),axis=1).astype(np.float32)
                centroid=xyz.mean(0,dtype=np.float64)
                xyz=((xyz.astype(np.float64)-centroid)/100.).astype(np.float32)
                padded=np.zeros((2048,3),np.float32);padded[:len(xyz)]=xyz
                meta.update({'source_points':len(xyz),'centroid_mm':centroid.tolist(),
                             'split':('val' if (image_id//72)%5==2 else 'train') if kind=='train' else 'test'})
                rows.append((padded,len(xyz),fps_order(xyz).astype(np.int16),spatial_groups(xyz),meta))
    out.parent.mkdir(parents=True,exist_ok=True)
    if rows:
        np.savez(out, xyz=np.stack([r[0] for r in rows]),counts=np.array([r[1] for r in rows],np.int16),
                 fps=np.stack([r[2] for r in rows]),groups=np.stack([r[3] for r in rows]),
                 labels=np.array([r[4]['label'] for r in rows],np.int64),
                 validation=np.array([r[4]['split']=='val' for r in rows]))
    summary={'kind':kind,'sequence':seq,'retained':len(rows),'excluded':excluded,
             'instances':[r[4] for r in rows]}
    out.with_suffix('.json').write_text(json.dumps(summary))
    print(json.dumps({'prepared_sequence':seq,'kind':kind,'retained':len(rows),'excluded':len(excluded)}),flush=True)
    return summary


def assemble(kind):
    folder=ROOT/'processed'/'sequences'
    summaries=[json.loads(p.read_text()) for p in sorted(folder.glob(f'{kind}_*.json'))]
    splits=['train','val'] if kind=='train' else ['test']
    for split in splits:
        fields={k:[] for k in ['xyz','counts','fps','groups','labels']};instances=[]
        for s in summaries:
            if not s['retained']:continue
            with np.load(folder/f'{kind}_{s["sequence"]:06d}.npz') as d:
                take=d['validation'] if split=='val' else ~d['validation'] if split=='train' else np.ones(len(d['labels']),bool)
                for k in fields:fields[k].append(d[k][take])
                instances.extend([m for m,t in zip(s['instances'],take) if t])
        dest=ROOT/'processed'/split;dest.mkdir(exist_ok=True)
        for k,values in fields.items():
            arr=np.concatenate(values)
            np.save(dest/f'{k}.npy',arr)
        (dest/'instances.json').write_text(json.dumps(instances))
        counts=np.load(dest/'counts.npy');labels=np.load(dest/'labels.npy')
        record={'split':split,'instances':len(instances),'class_counts':np.bincount(labels,minlength=30).tolist(),
                'source_point_quantiles':np.quantile(counts,[0,.25,.5,.75,1]).tolist(),
                'gt_visible_mask':True,'full_input_centroid_normalization':True}
        (dest/'summary.json').write_text(json.dumps(record,indent=2))
        print(json.dumps(record),flush=True)
    excluded=[r for s in summaries for r in s['excluded']]
    (ROOT/'processed'/f'{kind}_excluded.json').write_text(json.dumps(excluded))


def main():
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['train','test'],required=True);p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    name='tless_train_primesense.zip' if args.kind=='train' else 'tless_test_primesense_bop19.zip'
    archive=ROOT/'raw'/name
    if not (ROOT/'raw'/(name+'.verified.json')).exists():raise RuntimeError('Archive is not SHA256-verified')
    with zipfile.ZipFile(archive) as z:
        seqs=sorted({int(n.split('/')[1]) for n in z.namelist() if n.endswith('/scene_camera.json')})
    with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(process_sequence,[(args.kind,s,str(archive)) for s in seqs]))
    assemble(args.kind)


if __name__=='__main__':main()
