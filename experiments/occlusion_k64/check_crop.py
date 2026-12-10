"""Check crop boundaries, observed-point uniqueness and the intact training path."""
import torch

from me2503_gp.data import load
from me2503_gp.occlusion import apply_occlusion, sample_visible_cells, visible_mask

device = torch.device("cuda")
pool = load("train", 512, device)[0][:128]
generator = torch.Generator(device=device).manual_seed(1717)
visible = visible_mask(pool, generator)
survivors = visible.sum(1)
assert torch.all((survivors >= 231) & (survivors <= 384))
idx = sample_visible_cells(pool, visible, 64, generator)
assert visible.gather(1, idx).all()
assert idx.sort(1).values.diff(dim=1).gt(0).all()
before = torch.arange(64, device=device).expand(len(pool), -1).clone()
after = apply_occlusion(pool, before.clone(), generator)
changed = (before != after).any(1).sum().item()
assert 0 < changed < len(pool)
print(f"Verified 128 training views; mixed batch changed {changed}/128; "
      f"retained {survivors.min().item()}–{survivors.max().item()} pool points.", flush=True)
