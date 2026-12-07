"""Recompute every published accuracy from per-instance predictions (NumPy only)."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from .config import PROJECT

def key(r):
    return f"{r['recipe']}__{r['model']}__{r['method']}__k{r['budget']}__seed{r['seed']}"

def check(row, pred, labels):
    assert pred.shape==labels.shape and len(labels)==6398
    assert np.isin(pred,np.arange(30)).all()
    ca=np.array([(pred[labels==c]==c).mean() for c in range(30)])
    np.testing.assert_allclose(ca,row['class_accuracy'],rtol=0,atol=1e-12)
    assert abs(ca.mean()-row['macro_accuracy'])<1e-12
    assert abs((pred==labels).mean()-row['accuracy'])<1e-12
    assert row['instances']==len(labels)

def main():
    root=PROJECT/'results'
    rows=json.loads((root/'test_metrics.json').read_text())['records']
    arrays=np.load(root/'test_predictions.npz');labels=arrays['labels']
    assert len(set(arrays['sequence']))==20
    for r in rows:check(r,arrays[key(r)],labels)
    for row in csv.DictReader((root/'summary.csv').open()):
        group=[r for r in rows if r['model']==row['model'] and r['recipe']==row['recipe'] and r['budget']==int(row['budget'])]
        assert sorted(r['seed']for r in group)==[17,42,73]
        v=np.array([r['macro_accuracy']for r in group])*100
        assert abs(v.mean()-float(row['macro_mean_pct']))<1e-10
        assert abs(v.std(ddof=1)-float(row['macro_sd_pct']))<1e-10
    cr=json.loads((root/'classical_metrics.json').read_text())['records']
    cp=np.load(root/'classical_predictions.npz')
    for r in cr:check(r,cp[r['model']],cp['labels'])
    rr=json.loads((root/'rotation_metrics.json').read_text())['records']
    rp=np.load(root/'rotation_predictions.npz')
    for r in rr:
        check(r,rp[key(r)],rp['labels'])
        assert abs((rp[key(r)]==arrays[key(r)]).mean()-r['agreement_with_clean'])<1e-12
    for w in json.loads((PROJECT/'checkpoints/manifest.json').read_text())['checkpoints']:
        assert hashlib.sha256((PROJECT/w['file']).read_bytes()).hexdigest()==w['sha256']
    print(json.dumps({'verified_neural_runs':len(rows),'verified_classical_controls':len(cr),'verified_rotation_runs':len(rr),'verified_checkpoints':3}))

if __name__=='__main__':main()
