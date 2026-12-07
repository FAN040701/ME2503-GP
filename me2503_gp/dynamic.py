"""DGCNN architecture control and a first-block geometry modification.

Architecture reference: https://github.com/WangYueFt/dgcnn/blob/master/pytorch/model.py
Widths 64/64/128/256, dynamic k20 including self, 1024 embedding,
512/256 classifier, LeakyReLU .2 and dropout .5 follow that implementation.
We use the current matched training recipe, 30 classes and selected centering;
thus this is an architecture reproduction, not reproduction of paper scores.
"""
import torch
from torch import nn
from me2503_gp.ops import pool
from me2503_gp.geometry import center_input,triangle_features

DYNAMIC=['dgcnn_xyz','dgcnn_tri','dgcnn_tri_ppf']

def graph(h,mask=None):
    with torch.no_grad(),torch.autocast('cuda',enabled=False):
        h=h.float();sq=(h*h).sum(-1)
        distance=(sq[:,:,None]+sq[:,None,:]-2*h@h.transpose(1,2)).clamp_min(0)
        if mask is not None:distance.masked_fill_(~mask[:,None,:],torch.inf)
        return distance.topk(min(20,h.shape[1]),largest=False,dim=-1).indices

class DynamicGeometryNet(nn.Module):
    def __init__(self,kind='dgcnn_xyz'):
        super().__init__();self.kind=kind
        widths=[6 if kind!='dgcnn_tri_ppf' else 9,128,128,256]
        self.blocks=nn.ModuleList([nn.Sequential(nn.Conv2d(i,o,1,bias=False),nn.BatchNorm2d(o),nn.LeakyReLU(.2)) for i,o in zip(widths,[64,64,128,256])])
        self.fuse=nn.Sequential(nn.Conv1d(512,1024,1,bias=False),nn.BatchNorm1d(1024),nn.LeakyReLU(.2))
        self.head=nn.Sequential(nn.Linear(2048,512,bias=False),nn.BatchNorm1d(512),nn.LeakyReLU(.2),nn.Dropout(.5),nn.Linear(512,256),nn.BatchNorm1d(256),nn.LeakyReLU(.2),nn.Dropout(.5),nn.Linear(256,30))

    def forward(self,x,mask=None):
        from me2503_gp.geometry_extra import normal_features
        x=center_input(x,mask);h=x;b=torch.arange(len(x),device=x.device)[:,None,None];levels=[]
        for i,block in enumerate(self.blocks):
            idx=graph(h,mask)
            if i==0 and self.kind!='dgcnn_xyz':
                with torch.autocast('cuda',enabled=False):
                    edge=triangle_features(x.float(),idx)
                    if self.kind=='dgcnn_tri_ppf':edge=torch.cat((edge,normal_features(x.float(),idx,mask)[0]),-1)
            else:
                neighbor=h[b,idx];center=h[:,:,None].expand_as(neighbor);edge=torch.cat((neighbor-center,center),-1)
            h=block(edge.permute(0,3,1,2).contiguous()).amax(-1).transpose(1,2);levels.append(h)
        z=self.fuse(torch.cat(levels,-1).transpose(1,2).contiguous()).transpose(1,2)
        return self.head(pool(z,mask))
