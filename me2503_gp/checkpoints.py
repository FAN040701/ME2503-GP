"""Atomic model/optimizer/RNG snapshots for interruptible experimental jobs."""
import json
import os
import torch


def atomic_save(value,path):
    temp=path.with_suffix(path.suffix+'.tmp');torch.save(value,temp);os.replace(temp,path)


def save_state(out,model,opt,sched,epoch,best,best_epoch,elapsed,device):
    best_checkpoint=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
    atomic_save({'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),
        'epoch':epoch,'best':best,'best_epoch':best_epoch,'elapsed_seconds':elapsed,
        'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(device),
        'best_checkpoint':best_checkpoint},out/'last.pt')


def restore_state(out,model,opt,sched,device):
    if not (out/'last.pt').exists():return 0,None,0,0.
    state=torch.load(out/'last.pt',map_location=device,weights_only=False)
    model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);sched.load_state_dict(state['scheduler'])
    torch.set_rng_state(state['cpu_rng'].cpu());torch.cuda.set_rng_state(state['cuda_rng'].cpu(),device)
    atomic_save(state['best_checkpoint'],out/'best.pt')
    history=out/'history.jsonl'
    if history.exists():
        good=[]
        for line in history.read_text().splitlines():
            try:row=json.loads(line)
            except json.JSONDecodeError:continue
            if row['epoch']<=state['epoch']:good.append(line)
        history.write_text(''.join(line+'\n' for line in good))
    return state['epoch'],state['best'],state['best_epoch'],state['elapsed_seconds']
