"""Coverage-preserving stochastic training views. No label-dependent selection."""
import torch

@torch.no_grad()
def make_cells(source,k):
    orders=[];counts=[]
    for x in source.split(128):
        cell=torch.cdist(x.float(),x[:,:k].float()).argmin(-1)
        count=torch.zeros(len(x),k,dtype=torch.long,device=x.device)
        count.scatter_add_(1,cell,torch.ones_like(cell))
        if not bool((count>0).all()):raise ValueError('An anchor cell is empty')
        orders.append(cell.argsort(dim=1,stable=True));counts.append(count)
    order=torch.cat(orders);count=torch.cat(counts);start=count.cumsum(1)-count
    return order,count,start

def sample_cells(order,count,start,ids,generator):
    offset=(torch.rand(count[ids].shape,device=count.device,generator=generator)*count[ids]).long()
    return order[ids].gather(1,start[ids]+offset)
