"""Matched fitting: identical data, optimizer, augmentation and model selection."""
import argparse,fcntl,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from me2503_gp.ops import rotation_matrices
from me2503_gp.metrics import macro_accuracy
from me2503_gp.data import data
from me2503_gp.checkpoints import atomic_save,save_state,restore_state
from me2503_gp.models import build_model,MODELS
from me2503_gp.config import ROOT,OUT,LOG,run_dir
from me2503_gp.coverage import make_cells,sample_cells
from me2503_gp.occlusion import CROP_RECIPES, apply_occlusion

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--method',choices=['cc_fps'],default='cc_fps')
    p.add_argument('--budget',type=int,default=64);p.add_argument('--seed',type=int,default=17);p.add_argument('--epochs',type=int,default=240)
    p.add_argument('--device',default='cuda:0');p.add_argument('--batch-size',type=int,default=128);p.add_argument('--recipe',choices=['noise','cell_noise',*CROP_RECIPES],default='cell_noise');args=p.parse_args()
    out=run_dir(args.model,args.method,args.budget,args.seed,args.recipe)
    torch.set_num_threads(4);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed);device=torch.device(args.device)
    if device.type!='cuda':raise ValueError('Training uses CUDA BF16; use predict for CPU inference')
    torch.cuda.set_device(device)
    out=run_dir(args.model,args.method,args.budget,args.seed,args.recipe);out.mkdir(parents=True,exist_ok=True)
    lock=(out/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX)
    if (out/'summary.json').exists():print('Already complete',out,flush=True);return
    x,mask,y=data('train',args.method,args.budget,args.seed,device);vx,vm,vy=data('val',args.method,args.budget,args.seed,device)
    dynamic=args.recipe not in ['standard','noise']
    if dynamic:
        if args.method not in ['sor_fps','cc_fps'] or args.budget>128:raise ValueError('Dynamic recipes require FPS-based budgets <=128')
        source,_,_=data('train',args.method,512,args.seed,device)
        if args.recipe.startswith('cell'):cell_order,cell_count,cell_start=make_cells(source,args.budget)
    model=build_model(args.model).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=1e-5)
    code={str(q.name):hashlib.sha256(q.read_bytes()).hexdigest() for q in Path(__file__).parent.glob('*.py')}
    run={**vars(args),'task':'T-LESS 30-part classification','parameters':sum(p.numel() for p in model.parameters()),'selected_centroid':True,
         'checkpoint_selection':'validation macro accuracy','optimizer':'AdamW lr0.0015 wd1e-4 cosine 1e-5',
         'augmentation':'coverage-cell sampling with camera-plane crops, SO3 + Uniform(0,1)mm jitter' if args.recipe in CROP_RECIPES else {'standard':'SO3 + 0.2mm isotropic jitter','noise':'SO3 + Uniform(0,1)mm isotropic jitter','resample':'random K of 512 SORFPS, SO3 + 0.2mm jitter','resample_noise':'random K of 512 SORFPS, SO3 + Uniform(0,1)mm jitter','partial':'random K of 512 SORFPS after random-plane 0-35% crop (50% probability), SO3 + Uniform(0,1)mm jitter','paired_ce':'two independent K-of-512 subsets, SO3 + 0.2mm jitter; CE only','paired_consistency':'same paired views as paired_ce; CE + symmetric stopped-target KL(T=2), weight0.5','cell':'one random observed point per SORFPS Voronoi cell (512 candidate pool), SO3 + 0.2mm jitter','cell_noise':'coverage-cell random representative, SO3 + Uniform(0,1)mm jitter','cell_pair_ce':'two coverage-cell views + Uniform(0,1)mm jitter; CE only','cell_consistency':'same views as cell_pair_ce; CE + symmetric stopped-target KL(T=2), weight0.5'}[args.recipe],
         'torch':str(torch.__version__),'gpu':torch.cuda.get_device_name(device),'code_sha256_at_start':code}
    if args.recipe in CROP_RECIPES:
        probability, minimum, maximum = CROP_RECIPES[args.recipe]
        run['crop'] = dict(probability=probability, minimum=minimum, maximum=maximum)
    (out/'run.json').write_text(json.dumps(run,indent=2));print(json.dumps(run),flush=True)
    first,best,best_epoch,elapsed=restore_state(out,model,opt,sched,device)
    if best is None:best=-1
    start=time.monotonic()-elapsed
    # An independent augmentation generator gives all architectures matching
    # minibatch order/rotations/jitter despite different parameter counts.
    for epoch in range(first,args.epochs):
        g=torch.Generator(device=device);g.manual_seed(args.seed*100000+epoch)
        if args.recipe in CROP_RECIPES:
            crop_rng = torch.Generator(device=device).manual_seed(1000000000 + args.seed*100000 + epoch)
        t=time.monotonic();model.train();loss_sum=correct=seen=0
        for ids in torch.randperm(len(y),device=device,generator=g).split(args.batch_size):
            if len(ids)<2:continue
            q=torch.randn((len(ids),4),device=device,generator=g);q=q/q.norm(dim=1,keepdim=True);w,a,b,c=q.unbind(1)
            rot=torch.stack((1-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w),2*(a*b+c*w),1-2*(a*a+c*c),2*(b*c-a*w),2*(a*c-b*w),2*(b*c+a*w),1-2*(a*a+b*b)),1).reshape(-1,3,3)
            sigma=torch.rand((len(ids),1,1),device=device,generator=g)*.01 if args.recipe in ['noise','resample_noise','partial','cell_noise',*CROP_RECIPES,'cell_pair_ce','cell_consistency'] else .002
            paired=args.recipe in ['paired_ce','paired_consistency','cell_pair_ce','cell_consistency']
            if dynamic:
                sx=source[ids];rank=torch.rand(sx.shape[:2],device=device,generator=g)
                if args.recipe=='partial':
                    axis=torch.randn((len(ids),3),device=device,generator=g);projected=(sx*axis[:,None]).sum(-1)
                    drop=(torch.rand(len(ids),device=device,generator=g)*.35*512).long()
                    drop*=torch.rand(len(ids),device=device,generator=g)<.5
                    cut=projected.sort(1).values.gather(1,drop[:,None]);rank=rank.masked_fill(projected<cut,2)
                chosen=rank.topk(args.budget,dim=1,largest=False).indices
                if args.recipe.startswith('cell'):chosen=sample_cells(cell_order,cell_count,cell_start,ids,g)
                if args.recipe in CROP_RECIPES:
                    chosen = apply_occlusion(sx, chosen, crop_rng, *CROP_RECIPES[args.recipe])
                xx=sx[torch.arange(len(ids),device=device)[:,None],chosen]
                if paired:
                    rank2=torch.rand(sx.shape[:2],device=device,generator=g);chosen2=rank2.topk(args.budget,dim=1,largest=False).indices
                    if args.recipe.startswith('cell'):chosen2=sample_cells(cell_order,cell_count,cell_start,ids,g)
                    xx2=sx[torch.arange(len(ids),device=device)[:,None],chosen2]
                    xx=torch.cat((xx,xx2));rot=torch.cat((rot,rot))
                    if isinstance(sigma,torch.Tensor):sigma=torch.cat((sigma,sigma))
            else:xx=x[ids]
            xx=torch.bmm(xx,rot)+torch.randn(xx.shape,device=device,generator=g)*sigma
            mm=mask[ids] if mask is not None else None
            if mm is not None:xx=xx.masked_fill(~mm[...,None],0)
            opt.zero_grad(set_to_none=True)
            target=torch.cat((y[ids],y[ids])) if paired else y[ids]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(xx,mm);loss=torch.nn.functional.cross_entropy(logits,target)
                if hasattr(model,'auxiliary_loss'):loss=loss+model.auxiliary_loss()
                if args.recipe in ['paired_consistency','cell_consistency']:
                    a,b=logits.float().chunk(2);temperature=2.
                    kl=.5*(torch.nn.functional.kl_div((a/temperature).log_softmax(1),(b.detach()/temperature).softmax(1),reduction='batchmean')+torch.nn.functional.kl_div((b/temperature).log_softmax(1),(a.detach()/temperature).softmax(1),reduction='batchmean'))*temperature**2
                    loss=loss+.5*kl
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            loss.backward();opt.step();loss_sum+=float(loss.detach())*len(target);seen+=len(target);correct+=int((logits.argmax(1)==target).sum())
        model.eval();pred=[]
        with torch.no_grad():
            for off in range(0,len(vy),args.batch_size):
                with torch.autocast('cuda',dtype=torch.bfloat16):z=model(vx[off:off+args.batch_size],vm[off:off+args.batch_size] if vm is not None else None)
                pred.append(z.argmax(1))
        score=macro_accuracy(torch.cat(pred),vy)
        if score>best:best=score;best_epoch=epoch+1;atomic_save({'model':model.state_dict(),'run':run,'epoch':best_epoch},out/'best.pt')
        sched.step();row={'epoch':epoch+1,'train_loss':loss_sum/seen,'train_accuracy':correct/seen,'val_macro_accuracy':score,'best_score':best,'best_epoch':best_epoch,'seconds':time.monotonic()-t,'elapsed_seconds':time.monotonic()-start}
        with (out/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if epoch%10==0 or epoch+1==args.epochs:print(json.dumps(row),flush=True)
        if (epoch+1)%10==0 or epoch+1==args.epochs:save_state(out,model,opt,sched,epoch+1,best,best_epoch,row['elapsed_seconds'],device)
    (out/'summary.json').write_text(json.dumps({**run,'best_score':best,'best_epoch':best_epoch,'seconds':time.monotonic()-start,'status':'complete'},indent=2))

if __name__=='__main__':main()
