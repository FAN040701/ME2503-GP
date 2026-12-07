"""Selected-point centering, triangle features and compact EdgeConv."""
import torch
from torch import nn
from me2503_gp.ops import pool

MODELS=['xyz_local','tri_local','hybrid_local','xyz_dual','tri_dual','hybrid_dual']

def center_input(x,mask=None):
    if mask is None:return x-x.mean(1,keepdim=True)
    w=mask[...,None].to(x.dtype)
    return (x-(x*w).sum(1,keepdim=True)/w.sum(1,keepdim=True).clamp_min(1))*w

def neighbor_indices(x,mask=None,dual=False):
    with torch.no_grad(),torch.autocast('cuda',enabled=False):
        # Direct small-cloud distances avoid cancellation near zero. At dense
        # N, matrix-multiplication distances are ~6x faster on this H100 setup.
        mode='use_mm_for_euclid_dist_if_necessary' if x.shape[1]>512 else 'donot_use_mm_for_euclid_dist'
        d=torch.cdist(x.float(),x.float(),compute_mode=mode)
        d.diagonal(dim1=1,dim2=2).fill_(torch.inf)
        if mask is not None:d.masked_fill_(~mask[:,None,:],torch.inf)
        k=min(16,x.shape[1]-1)
        if not dual:return d.topk(k,dim=-1,largest=False,sorted=True).indices
        # Eight nearest neighbors and eight context neighbors selected by
        # equally spaced distance ranks. Same edge/parameter budget as local.
        ordered=d.argsort(dim=-1,stable=True)
        local=min(8,k);remaining=k-local
        count=(mask.sum(1) if mask is not None else torch.full((len(x),),x.shape[1],device=x.device))-1
        if not remaining:return ordered[...,:k]
        fractions=torch.linspace(0,1,remaining,device=x.device)
        ranks=(local+(count[:,None]-1-local).clamp_min(0)*fractions).round().long()
        context=ordered.gather(-1,ranks[:,None,:].expand(-1,x.shape[1],-1))
        return torch.cat((ordered[...,:local],context),-1)

def triangle_features(x,idx):
    batch=torch.arange(len(x),device=x.device)[:,None,None]
    a=x[:,:,None].expand(-1,-1,idx.shape[-1],-1);b=x[batch,idx];delta=b-a
    ri=a.norm(dim=-1);rj=b.norm(dim=-1);length=delta.norm(dim=-1)
    eps=1e-6
    # Sides of triangle (selected centroid, center, neighbor), plus cosines.
    origin_cos=(a*b).sum(-1)/(ri*rj).clamp_min(eps)
    center_cos=(-a*delta).sum(-1)/(ri*length).clamp_min(eps)
    neighbor_cos=(b*delta).sum(-1)/(rj*length).clamp_min(eps)
    return torch.stack((ri,rj,length,origin_cos.clamp(-1,1),center_cos.clamp(-1,1),neighbor_cos.clamp(-1,1)),-1)

class GeometryEdgeNet(nn.Module):
    def __init__(self,kind='xyz_local'):
        super().__init__()
        if kind not in MODELS:raise ValueError(kind)
        self.kind=kind;self.dual=kind.endswith('_dual');self.mode=kind.split('_')[0]
        inputs=12 if self.mode=='hybrid' else 6
        self.layers=nn.ModuleList([nn.Sequential(nn.Conv2d(a,b,1,bias=False),nn.BatchNorm2d(b),nn.ReLU()) for a,b in [(inputs,32),(64,64),(128,128)]])
        self.fuse=nn.Sequential(nn.Conv1d(224,256,1,bias=False),nn.BatchNorm1d(256),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(512,256,bias=False),nn.BatchNorm1d(256),nn.ReLU(),nn.Dropout(.2),nn.Linear(256,128,bias=False),nn.BatchNorm1d(128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,30))

    def forward(self,x,mask=None):
        x=center_input(x,mask)
        idx=neighbor_indices(x,mask,self.dual)
        with torch.autocast('cuda',enabled=False):
            tri=triangle_features(x.float(),idx) if self.mode!='xyz' else None
        batch=torch.arange(len(x),device=x.device)[:,None,None];h=x;levels=[]
        for li,layer in enumerate(self.layers):
            neighbor=h[batch,idx];center=h[:,:,None].expand_as(neighbor)
            edge=torch.cat((center,neighbor-center),-1)
            if li==0 and self.mode=='tri':edge=tri
            elif li==0 and self.mode=='hybrid':edge=torch.cat((edge,tri),-1)
            h=layer(edge.permute(0,3,1,2).contiguous()).amax(-1).transpose(1,2)
            levels.append(h)
        z=self.fuse(torch.cat(levels,-1).transpose(1,2).contiguous()).transpose(1,2)
        return self.head(pool(z,mask))
