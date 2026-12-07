"""Fixed observed-point inputs, selected by cached CC + FPS indices."""
import numpy as np
import torch
from .config import BASE
from .ops import gather

def load(split, budget, device):
    if split not in ['train','val','test']:
        raise ValueError(split)
    if not 16 <= budget <= 512:
        raise ValueError('Budget must be in [16, 512]')
    folder = BASE / 'processed' / split
    indices = np.load(folder / 'cc_fps.npy')[:, :budget].astype(np.int64)
    xyz = np.load(folder / 'xyz.npy')
    counts = np.load(folder / 'counts.npy')
    if not ((indices >= 0) & (indices < counts[:, None])).all():
        raise ValueError('Selector contains a padded or invalid point')
    x = gather(torch.as_tensor(xyz, device=device), torch.as_tensor(indices, device=device))
    return x, None, torch.as_tensor(np.load(folder / 'labels.npy'), device=device)

def data(split, method, k, seed, device):
    if split not in ['train','val']:
        raise ValueError('Training loader accepts train/val only')
    if method != 'cc_fps':
        raise ValueError(method)
    return load(split, k, device)
