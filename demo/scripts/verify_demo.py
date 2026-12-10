"""Check data provenance, inference, rotation and geometry against real assets."""
import json,time,urllib.request
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def get(path,body=None):
    r=urllib.request.Request('http://127.0.0.1:8765'+path,data=json.dumps(body).encode() if body else None,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(r,timeout=60) as f:return json.load(f)
def main():
    m=get('/api/meta');out={'device':m['device'],'torch':m['torch'],'bundle_bytes':m['bundle_bytes'],'cases':{},'rotations':{},'noise':{},'cad':{}}
    assert m['parameters']==247550
    assert m['bundle_bytes']<=30*1024**2
    b=np.load(ROOT/'data/demo_bundle.npz',allow_pickle=False)
    for c in m['cases']:
        cid=c['case_id'];r=get('/api/infer',{'case_id':cid})
        expected=c['precomputed_preds']['published_clean'][1]
        assert r['prediction']==expected,(cid,r['prediction'],expected)
        assert b[cid+'/cad_dists_512x30_mm'].shape==(512,30)
        assert np.isfinite(b[cid+'/cad_dists_512x30_mm']).all()
        assert len(b[cid+'/cad_faces'])<=4000
        out['cases'][cid]={'prediction':r['prediction'],'published_seed42':expected,'compute_ms':r['compute_ms']}
    for cid in ['case_compress_obj25','case_compress_obj18','case_compress_obj29']:
        r=get('/api/rotation-check',{'case_id':cid});out['rotations'][cid]=r
        assert r['same_class']==20
    for noise in [0,1,2,3.7,4,5]:
        r=get('/api/infer',{'mode':'B','case_id':'case_compress_obj29','sigma':noise})
        out['noise'][str(noise)]={k:r[k] for k in ['prediction','compute_ms','normal_tilt_ratio']}
        for side in ['sparse','dense']:out['noise'][str(noise)][side]={k:r[side][k] for k in ['radius_mm','mean_tilt']}
    assert out['noise']['2']['dense']['mean_tilt']>out['noise']['2']['sparse']['mean_tilt']
    out['trap']={}
    for selector in ['raw','sor','clean']:
        r=get('/api/infer',{'mode':'C','case_id':'case_trap_obj26','selector':selector})
        out['trap'][selector]={k:r[k] for k in ['prediction','removed_selected_count','centroid_shift_mm','compute_ms']}
    assert out['trap']['clean']['prediction']==26 and out['trap']['raw']['prediction']!=26
    for cid in ['case_paradox_obj01','case_paradox_obj26']:
        out['cad'][cid]={}
        for selector,k in [('coverage',64),('grad',8),('cges',1),('cges',2),('cges',4),('cges',64)]:
            r=get('/api/infer',{'mode':'D1','case_id':cid,'selector':selector,'k':k})
            out['cad'][cid][f'{selector}_{k}']={key:r[key] for key in ['prediction','compatible_max','compatible_q95','sister_max','sister_q95','selection_ms','compute_ms']}
        assert len(out['cad'][cid]['cges_4']['compatible_max'])==1
    for cid in ['case_occl_recover_obj24','case_occl_tradeoff_obj01']:
        r=get('/api/infer',{'mode':'D2','case_id':cid});out[cid]=r['replay']
    out['latency_ms']={}
    for mode,cid in [('A','case_compress_obj25'),('B','case_compress_obj29'),('C','case_trap_obj26'),('D1','case_paradox_obj01')]:
        timings=[]
        for _ in range(20):
            t=time.perf_counter();get('/api/infer',{'mode':mode,'case_id':cid,'sigma':2,'selector':'cges','k':4});timings.append((time.perf_counter()-t)*1000)
        out['latency_ms'][mode]={'median':float(np.median(timings)),'p95':float(np.percentile(timings,95))}
    (ROOT/'qa/backend_checks.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:out[k] for k in ['rotations','latency_ms','trap']},indent=2))
if __name__=='__main__':main()
