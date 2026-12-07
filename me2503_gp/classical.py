"""Validation-selected RBF SVM controls from 64 observed points."""
import argparse
import itertools
import json
import joblib
import numpy as np
from scipy.spatial.distance import pdist
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from .config import BASE, ROOT
from .metrics import metrics

def features(split):
    folder=BASE/'processed'/split
    indices=folder/'cc_fps.npy'
    src=np.load(folder/'xyz.npy',mmap_mode='r');idx=np.load(indices)[:,:64];xyz=src[np.arange(len(src))[:,None],idx].astype('float64')
    values=[]
    for points in xyz:
        p=points-points.mean(0);r=np.linalg.norm(p,axis=1);d=pdist(p)
        spectrum=np.sqrt(np.maximum(np.linalg.eigvalsh(p.T@p/len(p)),0))
        values.append(np.r_[np.quantile(r,[0,.1,.25,.5,.75,.9,1]),np.quantile(d,[0,.1,.25,.5,.75,.9,1]),spectrum,r.mean(),r.std(),d.mean(),d.std()])
    allstats=np.array(values);rms=np.sqrt((xyz-xyz.mean(1,keepdims=True))**2).reshape(len(xyz),-1) # replaced by exact RMS norm below
    rms=np.sqrt(((xyz-xyz.mean(1,keepdims=True))**2).sum(2).mean(1))[:,None]
    return {'size_only':rms,'geometry_statistics':allstats},np.load(folder/'labels.npy')

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['train','test'],required=True);a=p.parse_args()
    dest=ROOT/'classical';dest.mkdir(parents=True,exist_ok=True)
    if a.stage=='train':
        x,y=features('train');vx,vy=features('val');rows=[];selected={}
        for kind in ['size_only','geometry_statistics']:
            best=-1.
            for c,gamma in itertools.product([1,10,100],['scale',.01,.1,1.]):
                m=make_pipeline(StandardScaler(),SVC(C=c,gamma=gamma,kernel='rbf',cache_size=1024))
                m.fit(x[kind],y);row={'model':kind,'C':c,'gamma':gamma,**metrics(m.predict(vx[kind]),vy)}
                rows.append(row)
                if row['macro_accuracy']>best:
                    best=row['macro_accuracy'];selected[kind]=row;joblib.dump(m,dest/(kind+'.joblib'))
                print(kind,c,gamma,row['macro_accuracy'],flush=True)
        (dest/'validation.json').write_text(json.dumps({'records':rows,'selected':selected},indent=2))
    else:
        x,y=features('test');rows=[]
        for kind in ['size_only','geometry_statistics']:
            m=joblib.load(dest/(kind+'.joblib'));pred=m.predict(x[kind])
            rows.append({'model':kind,'budget':64,**metrics(pred,y)})
            np.savez_compressed(dest/(kind+'_test.npz'),predictions=pred,labels=y)
        (dest/'test.json').write_text(json.dumps({'records':rows},indent=2))
        print(json.dumps(rows))

if __name__=='__main__':main()
