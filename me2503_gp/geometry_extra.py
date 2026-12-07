"""Small, separately ablatable geometry additions, computed from selected XYZ."""
import torch
from torch import nn
from me2503_gp.ops import pool
from me2503_gp.geometry import GeometryEdgeNet,MODELS,center_input,neighbor_indices,triangle_features

EXTRA=['lengths_local','tri_skip_local','tri_skip_dual','ppf_local','tri_ppf_local','tri_ppf_conf_local','tri_rppf_local','tri_localref_local','tri_mix_local','tri_mean_local','xyz_mix_local','tri_gate_local','tri_ppf_large_local','tri_ppf_multi_local','tri_ppf_mean_local','tri_ppf_mix_local','tri_ppf_parity_local','tri_ppf_attention_local','xyz_attention_local','xyz_mean_local']
from me2503_gp.dynamic import DYNAMIC,DynamicGeometryNet
ALL_MODELS=MODELS+EXTRA+DYNAMIC

def normals_and_confidence(x,mask=None,k=12):
    with torch.no_grad(),torch.autocast('cuda',enabled=False):
        if k<=16:idx=neighbor_indices(x.float(),mask,False)[...,:k]
        else:
            distance=torch.cdist(x.float(),x.float(),compute_mode='donot_use_mm_for_euclid_dist');distance.diagonal(dim1=1,dim2=2).fill_(torch.inf)
            if mask is not None:distance.masked_fill_(~mask[:,None,:],torch.inf)
            idx=distance.topk(min(k,x.shape[1]-1),largest=False,dim=-1).indices
        b=torch.arange(len(x),device=x.device)[:,None,None]
        points=torch.cat((x[:,:,None],x[b,idx]),2).float()
        d=points-points.mean(2,keepdim=True)
        cov=d.transpose(-1,-2)@d/points.shape[2]
        eig,vec=torch.linalg.eigh(cov)
        eig=eig.clamp_min(0)
        conf=((eig[...,1]-eig[...,0])/eig[...,2].clamp_min(1e-8)).clamp(0,1)
        return vec[...,0],conf

def unsigned_relations(ni,nj,direction,parity=False):
    signed=torch.stack(((ni*nj).sum(-1),(ni*direction).sum(-1),(nj*direction).sum(-1)),-1).clamp(-1,1)
    values=signed.abs()
    # Flipping either PCA normal changes exactly two factors, so this product
    # retains the joint sign information without requiring oriented normals.
    if parity:values=torch.cat((values,signed.prod(-1,keepdim=True)),-1)
    return values

def normal_features(x,idx,mask=None,weighted=False,k=12,parity=False):
    n,c=normals_and_confidence(x,mask,k)
    b=torch.arange(len(x),device=x.device)[:,None,None]
    ni=n[:,:,None];nj=n[b,idx];delta=x[b,idx]-x[:,:,None]
    direction=delta/delta.norm(dim=-1,keepdim=True).clamp_min(1e-6)
    vals=unsigned_relations(ni,nj,direction,parity)
    ci=c[:,:,None].expand(-1,-1,idx.shape[-1]);cj=c[b,idx]
    if weighted:vals=vals*torch.stack((ci*cj,ci,cj),-1)
    return vals,torch.stack((ci,cj),-1)

def local_reference_features(x,idx):
    b=torch.arange(len(x),device=x.device)[:,None,None]
    neighbors=x[b,idx];ref=torch.cat((x[:,:,None],neighbors),2).mean(2,keepdim=True)
    a=x[:,:,None]-ref;c=neighbors-ref;d=neighbors-x[:,:,None]
    ri=a.norm(dim=-1).expand_as(idx);rj=c.norm(dim=-1);dl=d.norm(dim=-1)
    angle0=(a*c).sum(-1)/(ri*rj).clamp_min(1e-6)
    angle1=(-a*d).sum(-1)/(ri*dl).clamp_min(1e-6)
    angle2=(c*d).sum(-1)/(rj*dl).clamp_min(1e-6)
    return torch.stack((ri,rj,dl,angle0.clamp(-1,1),angle1.clamp(-1,1),angle2.clamp(-1,1)),-1)

class ExtraGeometryNet(GeometryEdgeNet):
    def __init__(self,kind):
        super().__init__('tri_dual' if kind.endswith('_dual') else 'tri_local')
        self.extra_kind=kind;self.skip=kind.startswith('tri_skip')
        width={'lengths_local':3,'ppf_local':6,'tri_ppf_local':9,'tri_ppf_conf_local':11,'tri_rppf_local':11,'tri_localref_local':12,'tri_ppf_large_local':9,'tri_ppf_multi_local':12,'tri_ppf_mean_local':9,'tri_ppf_mix_local':9,'tri_ppf_parity_local':10,'tri_ppf_attention_local':9}.get(kind,6)
        if width!=6:self.layers[0][0]=nn.Conv2d(width,32,1,bias=False)
        if self.skip:
            self.layers[1][0]=nn.Conv2d(70,64,1,bias=False)
            self.layers[2][0]=nn.Conv2d(134,128,1,bias=False)
        if kind=='tri_gate_local':self.pool_gate=nn.ParameterList([nn.Parameter(torch.zeros(w)) for w in [32,64,128]])
        if 'attention' in kind:
            self.edge_attention=nn.ModuleList([nn.Conv2d(w,1,1) for w in [32,64,128]])
            for attention in self.edge_attention:nn.init.zeros_(attention.weight);nn.init.zeros_(attention.bias)

    def forward(self,x,mask=None):
        x=center_input(x,mask);idx=neighbor_indices(x,mask,self.dual)
        with torch.autocast('cuda',enabled=False):
            tri=triangle_features(x.float(),idx);geometry=tri
            if self.extra_kind=='lengths_local':geometry=tri[...,:3]
            elif 'ppf' in self.extra_kind:
                pp,conf=normal_features(x.float(),idx,mask,self.extra_kind=='tri_rppf_local',24 if self.extra_kind=='tri_ppf_large_local' else 12,parity=self.extra_kind=='tri_ppf_parity_local')
                geometry=torch.cat((tri[...,:3] if self.extra_kind=='ppf_local' else tri,pp),-1)
                if self.extra_kind in ['tri_ppf_conf_local','tri_rppf_local']:geometry=torch.cat((geometry,conf),-1)
                if self.extra_kind=='tri_ppf_multi_local':geometry=torch.cat((geometry,normal_features(x.float(),idx,mask,k=24)[0]),-1)
            elif self.extra_kind=='tri_localref_local':geometry=torch.cat((tri,local_reference_features(x.float(),idx)),-1)
        batch=torch.arange(len(x),device=x.device)[:,None,None];h=x;levels=[]
        for li,layer in enumerate(self.layers):
            if li==0:
                edge=geometry
                if self.extra_kind in ['xyz_mix_local','xyz_attention_local','xyz_mean_local']:
                    neighbor=h[batch,idx];center=h[:,:,None].expand_as(neighbor);edge=torch.cat((center,neighbor-center),-1)
            else:
                neighbor=h[batch,idx];center=h[:,:,None].expand_as(neighbor);edge=torch.cat((center,neighbor-center),-1)
                if self.skip:edge=torch.cat((edge,tri),-1)
            features=layer(edge.permute(0,3,1,2).contiguous())
            if 'attention' in self.extra_kind:
                weights=self.edge_attention[li](features).float().softmax(-1).to(features.dtype)
                h=.5*(features.amax(-1)+(features*weights).sum(-1))
            elif self.extra_kind in ['tri_mean_local','tri_ppf_mean_local','xyz_mean_local']:h=features.mean(-1)
            elif self.extra_kind in ['tri_mix_local','xyz_mix_local','tri_ppf_mix_local']:h=.5*(features.amax(-1)+features.mean(-1))
            elif self.extra_kind=='tri_gate_local':
                alpha=self.pool_gate[li].sigmoid()[None,:,None];h=alpha*features.amax(-1)+(1-alpha)*features.mean(-1)
            else:h=features.amax(-1)
            h=h.transpose(1,2);levels.append(h)
        z=self.fuse(torch.cat(levels,-1).transpose(1,2).contiguous()).transpose(1,2)
        return self.head(pool(z,mask))

def build_model(kind):
    if kind in DYNAMIC:return DynamicGeometryNet(kind)
    return GeometryEdgeNet(kind) if kind in MODELS else ExtraGeometryNet(kind)
