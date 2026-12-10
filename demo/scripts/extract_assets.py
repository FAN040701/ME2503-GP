"""Extract the nine published test cases on the machine holding T-LESS.

Run with ME2503_DATA_ROOT set, then pass the output to build_demo_bundle.py.
Only reads the dataset. The intermediate contains the original CAD triangles.
"""
import argparse, ast, io, json, os, zipfile
from pathlib import Path
from typing import Tuple
import numpy as np
from PIL import Image

CASES = {'case_compress_obj25':3994, 'case_compress_obj18':1268,
         'case_compress_obj29':54, 'case_trap_obj26':3959,
         'case_paradox_obj01':1601, 'case_paradox_obj26':694,
         'case_occl_obj22':3703, 'case_occl_recover_obj24':2756,
         'case_occl_tradeoff_obj01':1445}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-root',type=Path,default=Path(os.environ.get('ME2503_DATA_ROOT','data')))
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); b=a.data_root; t=b/'processed/test'; e=t/'ext'
    arrays={k:np.load(t/(k+'.npy'),mmap_mode='r') for k in ['xyz','counts','labels','cc_full','cc_fps']}
    ext={k:np.load(e/(k+'.npy'),mmap_mode='r') for k in ['raw_fps','sor_fps','centroids_mm','pose_R','pose_t_mm','visib_fract']}
    instances=json.loads((t/'instances.json').read_text())
    out={}
    # Reuse the repository's PLY parser without importing its data-preparation CLI.
    tree=ast.parse((a.repo/'me2503_gp/ext/prepare_ext.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_read_ply_mesh')
    ns={'np':np,'io':io,'Tuple':Tuple}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'<repo PLY parser>','exec'),ns)
    with zipfile.ZipFile(b/'raw/tless_models.zip') as z:
        prefix=next(n for n in z.namelist() if n.endswith('models_cad/obj_000001.ply')).rsplit('/',1)[0]
        for oid in range(1,31):
            v,f=ns['_read_ply_mesh'](z.read(f'{prefix}/obj_{oid:06d}.ply'))
            out[f'cad/{oid}/verts']=v;out[f'cad/{oid}/faces']=f
    with zipfile.ZipFile(b/'raw/tless_test_primesense_bop19.zip') as z:
        for key,i in CASES.items():
            pre=key+'/'; m=instances[i]; n=int(arrays['counts'][i])
            xyz=arrays['xyz'][i,:n].astype(np.float32)
            center=ext['centroids_mm'][i].astype(np.float32)
            out[pre+'xyz_raw_mm']=xyz*100+center
            out[pre+'xyz_original_100mm']=xyz
            for name,src in [('idx_cc_full',arrays['cc_full']),('idx_cc_fps512',arrays['cc_fps']),('idx_raw_fps64',ext['raw_fps']),('idx_sor_fps64',ext['sor_fps'])]:
                x=src[i]; x=x[x>=0];out[pre+name]=x[:64 if '64' in name else len(x)].astype(np.int32)
            for name in ['pose_R','pose_t_mm','centroids_mm']:
                out[pre+name]=ext[name][i]
            prefix=f'test_primesense/{m["sequence"]:06d}'
            if f'{prefix}/rgb/{m["image_id"]:06d}.png' not in z.namelist(): prefix=f'test/{m["sequence"]:06d}'
            rgb=np.array(Image.open(io.BytesIO(z.read(f'{prefix}/rgb/{m["image_id"]:06d}.png'))).convert('RGB'))
            mask=np.array(Image.open(io.BytesIO(z.read(f'{prefix}/mask_visib/{m["image_id"]:06d}_{m["instance"]:06d}.png'))))>0
            ys,xs=np.where(mask); pad=max(18,int(max(np.ptp(ys),np.ptp(xs))*.25))
            y0,y1=max(0,ys.min()-pad),min(len(mask),ys.max()+pad+1)
            x0,x1=max(0,xs.min()-pad),min(mask.shape[1],xs.max()+pad+1)
            out[pre+'rgb_crop']=rgb[y0:y1,x0:x1];out[pre+'mask_crop']=mask[y0:y1,x0:x1]
            m.update(test_index=i,obj_id=int(arrays['labels'][i])+1,scene_id=m['sequence'],inst_id=m['instance'],visib_frac=float(ext['visib_fract'][i]))
            out[pre+'meta_json']=np.array(json.dumps(m))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,**out)
    print(json.dumps({'output':str(a.output),'bytes':a.output.stat().st_size,'cases':CASES}))

if __name__=='__main__': main()
