import torch

def pool(z, mask=None):
    if mask is None:
        return torch.cat((z.amax(-2),z.mean(-2)),dim=-1)
    w = mask.to(z.dtype).unsqueeze(-1)
    mx = z.masked_fill(~mask.unsqueeze(-1),-torch.inf).amax(-2)
    mean = (z*w).sum(-2)/w.sum(-2).clamp_min(1)
    return torch.cat((mx,mean),dim=-1)


def gather(x, idx):
    return x[torch.arange(len(x),device=x.device)[:,None],idx]


def rotation_matrices(batch, device):
    q = torch.randn(batch,4,device=device)
    q = q/q.norm(dim=1,keepdim=True)
    w,x,y,z = q.unbind(1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),dim=1).reshape(-1,3,3)
