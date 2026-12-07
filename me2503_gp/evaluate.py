"""FP32 evaluation of a saved checkpoint on a prepared split."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .data import load
from .metrics import metrics
from .predict import load_checkpoint, predict

def rotation(n):
    rng=np.random.default_rng(60041)
    q=rng.normal(size=(n,4));q/=np.linalg.norm(q,axis=1,keepdims=True)
    w,a,b,c=q.T
    return np.stack((1-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w),2*(a*b+c*w),1-2*(a*a+c*c),2*(b*c-a*w),2*(a*c-b*w),2*(b*c+a*w),1-2*(a*a+b*b)),1).reshape(-1,3,3).astype('float32')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--rotate',action='store_true')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(4);device=torch.device(a.device)
    model,config=load_checkpoint(a.checkpoint,device)
    x,_,y=load(a.split,config['budget'],device)
    if a.rotate:x=torch.bmm(x,torch.as_tensor(rotation(len(x)),device=device))
    predictions=predict(model,x);labels=y.cpu().numpy()
    row={**{k:config[k]for k in ['model','budget','seed','recipe']},'split':a.split,'rotate':a.rotate,**metrics(predictions,labels)}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output.with_suffix('.npz'),predictions=predictions,labels=labels)
    a.output.with_suffix('.json').write_text(json.dumps(row,indent=2)+'\n')
    print(json.dumps({k:v for k,v in row.items()if k!='class_accuracy'}))

if __name__=='__main__':main()
