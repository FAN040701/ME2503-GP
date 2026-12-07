"""Run the released three-seed configurations; training resumes automatically."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from .config import PROJECT

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,default=PROJECT/'configs/experiments.json')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--model')
    p.add_argument('--budget',type=int)
    p.add_argument('--recipe')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();cfg=json.loads(a.config.read_text())
    for r in cfg['experiments']:
        if any(getattr(a,k) is not None and getattr(a,k)!=r[k] for k in ['model','budget','recipe']):continue
        command=[sys.executable,'-m','me2503_gp.train','--device',a.device,'--epochs',str(cfg['epochs']),'--batch-size',str(cfg['batch_size'])]
        for k,v in r.items():command += ['--'+k,str(v)]
        print(' '.join(command),flush=True)
        if not a.dry_run:subprocess.run(command,check=True)

if __name__=='__main__':main()
