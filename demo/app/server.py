"""Offline, real PyTorch inference and auditable geometry for the oral demo."""
import base64, io, json, os, sys, threading, time
from pathlib import Path
from typing import Literal
import numpy as np
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from PIL import Image, ImageFilter

DEMO=Path(__file__).resolve().parents[1]
REPO=DEMO.parent
sys.path.insert(0,str(REPO))
from me2503_gp.predict import load_checkpoint
from me2503_gp.geometry_extra import normals_and_confidence
from me2503_gp.geometry import neighbor_indices
from me2503_gp.ext.cges import greedy_cges_single

torch.set_num_threads(int(os.environ.get('TSG_THREADS','2')))
device=torch.device(os.environ.get('TSG_DEVICE') or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'))
model,config=load_checkpoint(REPO/'checkpoints/geometry64_seed42.pt',device)
meta=json.loads((DEMO/'data/demo_meta.json').read_text())
bundle=np.load(DEMO/'data/demo_bundle.npz',allow_pickle=False)
cases={m['case_id']:{k.split('/',1)[1]:bundle[k] for k in bundle.files if k.startswith(m['case_id']+'/')} for m in meta['cases']}
lock=threading.Lock()
app=FastAPI(title='TSG-3D Live Inspector',docs_url=None,redoc_url=None)

def sync():
    if device.type=='cuda':torch.cuda.synchronize()
    elif device.type=='mps':torch.mps.synchronize()

def tensor(points):
    # Keep physical scale. Every UI coordinate is mm; model inputs are 100 mm.
    return torch.as_tensor(points*.01,dtype=torch.float32,device=device)[None]

def forward(points):
    sync(); start=time.perf_counter()
    with torch.inference_mode():
        logits=model(tensor(points),None)[0]
        prob=logits.softmax(-1).cpu().numpy(); z=logits.cpu().numpy()
    sync(); ms=(time.perf_counter()-start)*1000
    top=np.argsort(-prob)[:3]
    return {'prediction':int(top[0])+1,'confidence':float(prob[top[0]]),
            'top3':[{'obj_id':int(i)+1,'probability':float(prob[i])} for i in top],
            'logits':z.tolist(),'inference_ms':ms}

def normal_stats(points,baseline=None):
    with torch.inference_mode():
        x=tensor(points);n,conf=normals_and_confidence(x,k=12)
        v=n[0].cpu().numpy()
        if baseline is None:baseline=v
        dots=(v*baseline).sum(-1)
        tilt=np.degrees(np.arccos(np.clip(abs(dots),0,1)))
        v=np.where((dots<0)[:,None],-v,v)
        dist=torch.cdist(x,x,compute_mode='donot_use_mm_for_euclid_dist')[0]
        dist.fill_diagonal_(torch.inf)
        radius=float(dist.topk(12,largest=False).values[:,-1].median().cpu())*100
    return {'normals':v.tolist(),'confidence':conf[0].cpu().tolist(),
            'tilts':tilt.tolist(),'mean_tilt':float(tilt.mean()),'radius_mm':radius}

def rotation(angles):
    a,b,c=np.radians(angles);ca,sa,cb,sb,cc,sc=np.cos(a),np.sin(a),np.cos(b),np.sin(b),np.cos(c),np.sin(c)
    rx=np.array([[1,0,0],[0,ca,-sa],[0,sa,ca]])
    ry=np.array([[cb,0,sb],[0,1,0],[-sb,0,cb]])
    rz=np.array([[cc,-sc,0],[sc,cc,0],[0,0,1]])
    return (rz@ry@rx).astype(np.float32)

clean_cache={}
for cid,d in cases.items():
    pts=d['xyz_original_100mm']*100
    selected=pts[d['idx_cc_fps512']]
    clean_cache[cid]={'prediction':forward(selected[:64]),
                      'n64':normal_stats(selected[:64]),'n512':normal_stats(selected)}

class Query(BaseModel):
    case_id:str='case_compress_obj25'
    mode:Literal['A','B','C','D1','D2']='A'
    angles:list[float]=Field(default=[0.,0.,0.],min_length=3,max_length=3)
    sigma:float=Field(default=0.,ge=0,le=5)
    seed:int=Field(default=42,ge=0,le=2147483647)
    selector:Literal['clean','raw','sor','coverage','grad','cges']='clean'
    k:int=Field(default=64,ge=1,le=64)
    tau:float=Field(default=5.,ge=1,le=10)

def compute(q):
    start=time.perf_counter()
    if q.case_id not in cases:raise HTTPException(404,'Unknown case')
    if not np.isfinite(q.angles).all():raise HTTPException(422,'Finite angles required')
    d=cases[q.case_id]; m=json.loads(str(d['meta_json'])); raw=d['xyz_original_100mm']*100
    pool=raw[d['idx_cc_fps512']]; cache=clean_cache[q.case_id]
    selected=pool[:64]; result={'mode':q.mode,'case_id':q.case_id,'ground_truth':m['obj_id'],'baseline_prediction':cache['prediction']['prediction']}
    if q.mode=='A':
        R=rotation(q.angles); selected=selected@R.T
        result.update(forward(selected))
        result['max_logit_drift']=float(np.max(abs(np.array(result['logits'])-cache['prediction']['logits'])))
        result['same_class']=result['prediction']==cache['prediction']['prediction']
        with torch.inference_mode():idx=neighbor_indices(tensor(selected),None,False)[0].cpu().numpy()
        result['edges']=[[i,int(j)] for i,row in enumerate(idx) for j in row if i<int(j)]
        result['normals']=(np.array(cache['n64']['normals'])@R.T).tolist()
        result['rotation_matrix']=R.tolist()
    elif q.mode=='B':
        noise=np.random.default_rng(q.seed).normal(0,q.sigma,pool.shape).astype(np.float32)
        noisy=pool+noise;selected=noisy[:64]
        result.update(forward(selected))
        result['sparse']=normal_stats(selected,np.array(cache['n64']['normals'])) if q.sigma else {**cache['n64'],'tilts':[0]*64,'mean_tilt':0.}
        result['dense']=normal_stats(noisy,np.array(cache['n512']['normals'])) if q.sigma else {**cache['n512'],'tilts':[0]*512,'mean_tilt':0.}
        result['dense_points']=noisy.tolist();result['noise_sigma_mm']=q.sigma
        result['normal_tilt_ratio']=result['dense']['mean_tilt']/max(result['sparse']['mean_tilt'],1e-9)
    elif q.mode=='C':
        key={'raw':'idx_raw_fps64','sor':'idx_sor_fps64'}.get(q.selector,'idx_cc_fps512')
        idx=d[key][:64];selected=raw[idx];result.update(forward(selected))
        result['removed_flags']=d['outlier_mask_raw'][idx].tolist()
        result['removed_selected_count']=int(d['outlier_mask_raw'][idx].sum())
        result['centroid_shift_mm']=float(np.linalg.norm(selected.mean(0)-pool[:64].mean(0)))
    elif q.mode=='D1':
        dist=d['cad_dists_512x30_mm'];reference=cache['prediction']['prediction']
        begin=time.perf_counter()
        budget=max(q.k,4) if q.selector=='cges' else 4
        order,remaining=greedy_cges_single(dist[:,np.arange(30)!=reference-1],q.tau,budget)
        result['selection_ms']=(time.perf_counter()-begin)*1000
        if q.selector=='cges':idx=order[:q.k]
        elif q.selector=='grad':idx=d['grad_saliency_order'][:q.k]
        else:idx=np.arange(64)
        selected=pool[idx];ds=dist[idx]
        strict=(np.flatnonzero(ds.max(0)<=q.tau)+1).tolist()
        robust=(np.flatnonzero(np.quantile(ds,.95,axis=0)<=q.tau)+1).tolist()
        sis=int(d['sister_cad_id']); closest=d['sister_closest_512_mm'][idx]-d['centroids_mm']
        result.update(compatible_max=strict,compatible_q95=robust,reference_id=reference,
                      remaining_competitors=[int(x) for x in remaining[:max(q.k,4)]],
                      selected_indices=idx.tolist(),sister_distances=ds[:,sis-1].tolist(),sister_closest=closest.tolist(),
                      sister_max=float(ds[:,sis-1].max()),sister_q95=float(np.quantile(ds[:,sis-1],.95)))
        # Classification is defined at the trained 64-point budget.
        result.update(forward(selected) if len(selected)==64 else cache['prediction'])
        result['prediction_source']='selected 64 points' if len(selected)==64 else 'coverage-64 reference'
    else:
        result.update(forward(selected))
        result['replay']=m['precomputed_preds']
    result['points']=selected.tolist()
    result['correct']=result['prediction']==m['obj_id']
    result['compute_ms']=(time.perf_counter()-start)*1000
    return result

@app.get('/api/meta')
def metadata():return {**meta,'device':str(device),'parameters':sum(p.numel() for p in model.parameters()),'torch':torch.__version__}

@app.get('/api/case/{cid}')
def case(cid:str):
    if cid not in cases:raise HTTPException(404,'Unknown case')
    d=cases[cid];center=d['centroids_mm']
    rgb=d['rgb_crop'].copy();mask=d['mask_crop']
    contour=np.array(Image.fromarray((mask*255).astype(np.uint8)).filter(ImageFilter.FIND_EDGES))>0
    rgb[~mask]=(rgb[~mask]*.65).astype(np.uint8);rgb[contour]=[13,148,136]
    bio=io.BytesIO();Image.fromarray(rgb).save(bio,format='PNG')
    return {'meta':json.loads(str(d['meta_json'])),'rgb':'data:image/png;base64,'+base64.b64encode(bio.getvalue()).decode(),
            'raw':(d['xyz_original_100mm']*100).tolist(),'cc_full':d['idx_cc_full'].tolist(),'cc512':d['idx_cc_fps512'].tolist(),
            'outliers':d['outlier_mask_raw'].tolist(),'cad_vertices':(d['cad_verts_cam_mm']-center).tolist(),'cad_faces':d['cad_faces'].tolist(),
            'sister_vertices':(d['sister_cad_verts_cam_mm']-center).tolist(),'sister_faces':d['sister_cad_faces'].tolist()}

@app.post('/api/infer')
def infer(q:Query):
    with lock:return compute(q)

@app.post('/api/rotation-check')
def rotation_check(q:Query):
    with lock:
        d=cases.get(q.case_id)
        if d is None:raise HTTPException(404,'Unknown case')
        points=d['xyz_original_100mm'][d['idx_cc_fps512'][:64]]*100
        reference=clean_cache[q.case_id]['prediction'];rng=np.random.default_rng(q.seed)
        drift=0.;same=0
        for _ in range(20):
            mat,rtri=np.linalg.qr(rng.normal(size=(3,3)))
            mat=mat@np.diag(np.sign(np.diag(rtri)))
            mat[:,0]*=np.linalg.det(mat)
            r=forward(points@mat.astype(np.float32).T)
            same+=r['prediction']==reference['prediction']
            drift=max(drift,float(np.max(abs(np.array(r['logits'])-reference['logits']))))
        return {'trials':20,'same_class':same,'max_logit_drift':drift,'within_1e4':drift<1e-4}

@app.get('/')
def index():return FileResponse(DEMO/'app/static/index.html')

app.mount('/static',StaticFiles(directory=DEMO/'app/static'),name='static')
app.mount('/videos',StaticFiles(directory=DEMO/'videos'),name='videos')
