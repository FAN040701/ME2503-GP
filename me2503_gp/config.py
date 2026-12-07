"""Portable paths; configure before importing the package."""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get('ME2503_DATA_ROOT', str(PROJECT / 'data'))).expanduser().resolve()
ROOT = Path(os.environ.get('ME2503_RUN_ROOT', str(PROJECT / 'runs'))).expanduser().resolve()
OUT = ROOT / 'evaluations'
LOG = ROOT / 'logs'

def run_dir(model, method, k, seed, recipe='cell_noise'):
    return ROOT / recipe / model / method / f'k{k}' / f'seed{seed}'
