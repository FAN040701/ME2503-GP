"""Conservative connected-component filtering of observed points."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .prepare import fps_order

LEGACY_SOURCE_SHA256 = '46c508dae4e17a7323279229b1f31d839902da32e522f40aa8ebd23ea213ed37'

PARAMETERS={'neighbors':8,'radius_over_median_k_distance':3.,'minimum_main_fraction':.8,'maximum_small_fraction_of_main':.1,'minimum_gap_over_radius':2.,'minimum_retained_points':512}

def keep_components(p,inliers):
    q=p[inliers];distance,nn=cKDTree(q).query(q,k=9,workers=1);radius=max(3*float(np.median(distance[:,-1])),1e-6)
    rows=np.repeat(np.arange(len(q)),8);cols=nn[:,1:].ravel();take=distance[:,1:].ravel()<=radius
    graph=coo_matrix((np.ones(int(take.sum()),np.int8),(rows[take],cols[take])),shape=(len(q),len(q))).tocsr()
    count,label=connected_components(graph,directed=False);sizes=np.bincount(label);main=int(sizes.argmax());fraction=float(sizes[main]/len(q));keep=np.ones(len(q),bool)
    if fraction>=.8 and count>1:
        nearest=cKDTree(q[label==main]).query(q,k=1,workers=1)[0];gaps=np.full(count,np.inf);np.minimum.at(gaps,label,nearest)
        remove=(sizes<=.1*sizes[main])&(gaps>2*radius);remove[main]=False;keep=~remove[label]
    fallback=int(keep.sum())<512
    if fallback:keep[:]=True
    return inliers[keep],{'components':int(count),'main_fraction':fraction,'radius_mm':radius*100,'removed_points':int((~keep).sum()),'source_sor_points':len(q),'fallback':fallback}

def one(job):
    p,full=job;inliers=full[full>=0];keep,stats=keep_components(p,inliers)
    idx=keep[fps_order(p[keep],512)];padded=np.full(2048,-1,np.int16);padded[:len(keep)]=keep
    return idx.astype(np.int16),padded,stats
