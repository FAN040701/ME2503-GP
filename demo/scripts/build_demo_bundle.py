"""Build the offline demo from extract_assets.py output.

Exact unsigned distances use original CAD triangles, in the GT object pose.
Only visualization meshes are simplified. No sampled-CAD approximation is used.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
import trimesh
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from me2503_gp.predict import load_checkpoint
from me2503_gp.ext.cges import greedy_cges_single

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--extract',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'data')
    a=p.parse_args(); repo=Path(__file__).resolve().parents[2]; a.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    model,_=load_checkpoint(repo/'checkpoints/geometry64_seed42.pt',torch.device('cpu'))
    src=np.load(a.extract,allow_pickle=False); out={}; meshes={}; display={}
    for oid in range(1,31):
        mesh=trimesh.Trimesh(src[f'cad/{oid}/verts'],src[f'cad/{oid}/faces'],process=False)
        meshes[oid]=mesh
        display[oid]=mesh.simplify_quadric_decimation(face_count=4000) if len(mesh.faces)>4000 else mesh
    pred=np.load(repo/'results/test_predictions.npz')
    recipes={'no_crop':'cell_noise','crop25_light':'cell_crop25_light','crop50_strong':'cell_noise_occlusion'}
    replay={k:[np.load(repo/f'experiments/occlusion_k64/results/{v}/seed{s}/test.npz')['predictions'] for s in [17,42,73]] for k,v in recipes.items()}
    catalog=[]
    for case in sorted({k.split('/')[0] for k in src.files if k.startswith('case_')}):
        pre=case+'/'; data={k[len(pre):]:src[k] for k in src.files if k.startswith(pre)}
        meta=json.loads(str(data['meta_json'])); oid=meta['obj_id']; i=meta['test_index']
        sister={1:2,2:1,25:26,26:25,22:21}.get(oid,oid%30+1)
        pts=data['xyz_original_100mm'].astype(np.float32)*100
        idx=data['idx_cc_fps512']; p512=pts[idx]
        # Reconstruct object-frame coordinates in float64 for surface queries.
        center=data['centroids_mm'].astype(np.float64); R=data['pose_R'].astype(np.float64); t=data['pose_t_mm'].astype(np.float64)
        pobj=(p512.astype(np.float64)+center-t)@R
        distances=np.empty((512,30),np.float32); closest_sister=None
        for c,mesh in meshes.items():
            near,dist,_=trimesh.proximity.closest_point(mesh,pobj)
            distances[:,c-1]=dist
            if c==sister:closest_sister=(near@R.T+t).astype(np.float32)
        data['cad_dists_512x30_mm']=distances
        data['sister_closest_512_mm']=closest_sister
        data['sister_cad_id']=np.array(sister,np.int32)
        for which,c in [('',oid),('sister_',sister)]:
            mesh=display[c]
            data[which+'cad_verts_cam_mm']=(mesh.vertices@R.T+t).astype(np.float32)
            data[which+'cad_faces']=mesh.faces.astype(np.int32)
        mask=np.ones(len(pts),bool);mask[data['idx_cc_full']]=False;data['outlier_mask_raw']=mask
        x=torch.tensor((p512[:64]*.01)[None],requires_grad=True)
        logits=model(x,None); logits[0,logits.argmax()].backward()
        data['grad_saliency_order']=torch.argsort(-x.grad[0].norm(dim=-1)).numpy().astype(np.int32)
        model.zero_grad(set_to_none=True)
        precomputed={k:[int(arr[i])+1 for arr in arrs] for k,arrs in replay.items()}
        precomputed['published_clean']=[int(pred[f'cell_noise__tri_ppf_local__cc_fps__k64__seed{s}'][i])+1 for s in [17,42,73]]
        precomputed['xyz64']=[int(pred[f'cell_noise__xyz_local__cc_fps__k64__seed{s}'][i])+1 for s in [17,42,73]]
        measured={}
        with torch.no_grad():
            for name,sel in [('clean',idx[:64]),('raw',data['idx_raw_fps64']),('sor',data['idx_sor_fps64'])]:
                z=model(torch.tensor((pts[sel]*.01)[None]),None)
                measured[name]=int(z.argmax())+1
        reference=measured['clean']
        order,rem=greedy_cges_single(distances[:,np.arange(30)!=reference-1],5.,64)
        data['cges_order_tau5']=order
        meta.update(case_id=case,sister_id=sister,precomputed_preds=precomputed,measured_seed42=measured,
                    raw_selected_removed=int(mask[data['idx_raw_fps64']].sum()),
                    exact_surface_audit={'coverage_q95_sister':float(np.quantile(distances[:64,sister-1],.95)),
                                         'grad8_max_sister':float(distances[data['grad_saliency_order'][:8],sister-1].max()),
                                         'cges4_max_compatible':(np.flatnonzero(distances[order[:4]].max(0)<=5)+1).tolist(),
                                         'cges4_remaining_competitors':int(rem[3])})
        data['meta_json']=np.array(json.dumps(meta))
        out.update({pre+k:v for k,v in data.items()});catalog.append(meta)
        print(case,measured,meta['exact_surface_audit'],flush=True)
    np.savez_compressed(a.output/'demo_bundle.npz',**out)
    bundle=a.output/'demo_bundle.npz'
    assert bundle.stat().st_size<=30*1024**2
    doc={'schema_version':1,'seed':42,'coordinate_units':'mm','model_input_units':'100mm',
         'cad_distance_method':'Exact point-to-triangle on original CAD; ground-truth pose conditioned',
         'bundle_sha256':hashlib.sha256(bundle.read_bytes()).hexdigest(),'bundle_bytes':bundle.stat().st_size,
         'source_commit':'0395a18b279a8bfc97859757765f66b59b7c6261','seed_order':[17,42,73],'cases':catalog,
         'benchmarks':{'no_crop':76.88939066,'crop25_light':79.44,'crop50_strong':78.92331474,
                       'recognition_macro':76.991533,'cges64_macro':8.03,'cges4_unique_pct':88.65,
                       'cpu_preprocess_ms':13.2436,'h100_b1_inference_ms':1.72,'h100_b64_ms_per_instance':.0327}}
    (a.output/'demo_meta.json').write_text(json.dumps(doc,indent=2)+'\n')
    print('BUNDLE',bundle.stat().st_size)

if __name__=='__main__':main()
