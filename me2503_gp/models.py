"""Competitive XYZ architecture controls with the same observed-point input.

PointNet uses the MIT-licensed yanx27 reproduction (see vendor/).
PointNet++ SSG keeps its published MLP widths; for a sparse input it samples
N/2 then N/8 anchors and uses kNN groups (32/64, capped at available points).
This explicitly named kNN adaptation retains physical scale and avoids imposing
unit-sphere ball radii on points measured in units of 100 mm.
DGCNN uses the full-width dynamic-graph implementation in dynamic.py.
"""
import torch
from torch import nn
from me2503_gp.geometry import center_input
from me2503_gp.geometry_extra import build_model as legacy_build
from me2503_gp.vendor.pointnet_cls import get_model as ReferencePointNet
from me2503_gp.vendor.pointnet_utils import feature_transform_reguliarzer

MODELS=['pointnet_full','pointnet2_knn','dgcnn_xyz','dgcnn_tri_ppf',
        'xyz_local','tri_local','ppf_local','tri_ppf_local']

class PointNet(nn.Module):
    def __init__(self):
        super().__init__();self.net=ReferencePointNet(k=30,normal_channel=False)
        self.transform=None
    def forward(self,x,mask=None):
        if mask is not None:raise ValueError('PointNet control expects fixed observed K')
        result,self.transform=self.net(center_input(x,None).transpose(1,2).contiguous())
        return result
    def auxiliary_loss(self):
        with torch.autocast('cuda',enabled=False):
            return .001*feature_transform_reguliarzer(self.transform.float())

@torch.no_grad()
def fps(x,n):
    # Deterministic, rotation-invariant starting point except exact-distance ties.
    x=x.float();b=torch.arange(len(x),device=x.device)
    last=(x-x.mean(1,keepdim=True)).square().sum(-1).argmax(1)
    dist=torch.full(x.shape[:2],torch.inf,device=x.device);chosen=[]
    for _ in range(n):
        chosen.append(last)
        dist=torch.minimum(dist,(x-x[b,last][:,None]).square().sum(-1))
        last=dist.argmax(1)
    return torch.stack(chosen,1)

class SetAbstraction(nn.Module):
    def __init__(self,channels,group_all=False):
        super().__init__();self.group_all=group_all
        layers=[]
        for i,o in zip(channels[:-1],channels[1:]):
            layers.extend([nn.Conv2d(i,o,1),nn.BatchNorm2d(o),nn.ReLU()])
        self.mlp=nn.Sequential(*layers)
    def forward(self,xyz,features,n=None,k=None):
        b=torch.arange(len(xyz),device=xyz.device)[:,None,None]
        if self.group_all:
            anchors=xyz.new_zeros(len(xyz),1,3)
            relative=xyz[:,None]
            feats=features[:,None] if features is not None else None
        else:
            with torch.autocast('cuda',enabled=False):
                ai=fps(xyz,n)
                anchors=xyz[torch.arange(len(xyz),device=xyz.device)[:,None],ai]
                ids=torch.cdist(anchors.float(),xyz.float(),compute_mode='donot_use_mm_for_euclid_dist').topk(min(k,len(xyz[0])),largest=False).indices
            relative=xyz[b,ids]-anchors[:,:,None]
            feats=features[b,ids] if features is not None else None
        grouped=relative if feats is None else torch.cat((relative,feats),-1)
        out=self.mlp(grouped.permute(0,3,1,2).contiguous()).amax(-1).transpose(1,2)
        return anchors,out

class PointNet2KNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa1=SetAbstraction([3,64,64,128])
        self.sa2=SetAbstraction([131,128,128,256])
        self.sa3=SetAbstraction([259,256,512,1024],True)
        self.head=nn.Sequential(nn.Linear(1024,512),nn.BatchNorm1d(512),nn.ReLU(),nn.Dropout(.4),nn.Linear(512,256),nn.BatchNorm1d(256),nn.ReLU(),nn.Dropout(.4),nn.Linear(256,30))
    def forward(self,x,mask=None):
        if mask is not None:raise ValueError('PointNet++ control expects fixed K')
        x=center_input(x,None);n=x.shape[1]
        x,f=self.sa1(x,None,max(1,n//2),32)
        x,f=self.sa2(x,f,max(1,n//8),64)
        _,f=self.sa3(x,f)
        return self.head(f[:,0])

def build_model(kind):
    if kind=='pointnet_full':return PointNet()
    if kind=='pointnet2_knn':return PointNet2KNN()
    if kind not in MODELS:raise ValueError(kind)
    return legacy_build(kind)
