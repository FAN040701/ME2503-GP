"""Inference on arrays of already selected points, in physical units."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .models import build_model

def load_checkpoint(path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    config = state.get('run', state)
    model = build_model(config['model']).to(device).eval()
    model.load_state_dict(state['state_dict'] if 'state_dict' in state else state['model'])
    return model, config

@torch.no_grad()
def predict(model, x, batch_size=64):
    return torch.cat([model(v, None).argmax(1).cpu() for v in x.split(batch_size)]).numpy()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--input', type=Path, required=True, help='N x K x 3 or K x 3 .npy')
    p.add_argument('--units', choices=['mm','m','100mm'], default='mm')
    p.add_argument('--device', default='cpu')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    torch.set_num_threads(4)
    device = torch.device(a.device)
    model, config = load_checkpoint(a.checkpoint, device)
    x = np.load(a.input, allow_pickle=False).astype(np.float32)
    if x.ndim == 2:
        x = x[None]
    if x.ndim != 3 or x.shape[1:] != (config['budget'], 3) or not np.isfinite(x).all():
        raise ValueError(f"Expected finite N x {config['budget']} x 3 selected points")
    x *= {'mm':.01, 'm':10., '100mm':1.}[a.units]
    pred = predict(model, torch.as_tensor(x, device=device))
    result = {'object_ids':(pred+1).tolist(), 'labels_zero_based':pred.tolist()}
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))

if __name__ == '__main__':
    main()
