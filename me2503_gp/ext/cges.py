"""Ext-6 core algorithm: Submodular Contrastive Geometric Evidence Selection (CGES).

Given per-point distance matrix `dist_mm[j, h]` from candidate point `p_j` to
competing shape hypothesis `h`, defines the monotone submodular exclusion coverage:
    F(E) = | union_{p in E} { h in H_comp : d(p, h) > tau } |
with provable (1 - 1/e) fixed-budget approximation and (1 + ln |H_comp|) minimum
sufficient subset size guarantees.
"""
from __future__ import annotations

import numpy as np
import torch


def greedy_cges_single(
    dist_comp: np.ndarray,
    tau: float,
    budget: int,
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy greedy submodular max-coverage selection on `(N_pts, M_comp)` distance matrix.

    Returns:
      - `selected`: ordered indices of shape `(budget,)`
      - `remaining_amb`: remaining compatible competitors after each step `1..budget`
    """
    n_pts, m_comp = dist_comp.shape
    k_eff = min(budget, n_pts)
    reject = dist_comp > tau  # (N_pts, M_comp) bool
    uncovered = np.ones(m_comp, dtype=bool)
    used = np.zeros(n_pts, dtype=bool)

    selected = np.empty(k_eff, dtype=np.int32)
    remaining = np.empty(k_eff, dtype=np.int32)

    # Precompute tie-break margin (mean distance to competitors) for crisp deterministic tie-breaking
    margin = dist_comp.mean(axis=1)

    for step in range(k_eff):
        if uncovered.any():
            gains = (reject[:, uncovered]).sum(axis=1).astype(np.float64)
            # Small deterministic margin tie-breaker (< 0.5 so never overrides integer coverage gain)
            score = gains + 1e-4 * np.tanh(margin / max(tau, 1e-6))
            score[used] = -1e18
            best = int(np.argmax(score))
            uncovered &= ~reject[best]
        else:
            # Once all competitors are excluded, pick highest-margin unused point (or spread)
            score = margin.copy()
            score[used] = -1e18
            best = int(np.argmax(score))
        used[best] = True
        selected[step] = best
        remaining[step] = int(uncovered.sum())

    return selected, remaining


@torch.no_grad()
def greedy_cges_batch_gpu(
    dist_comp: torch.Tensor,
    tau: float,
    budget: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU-vectorized submodular greedy selection on `(B, N_pts, M_comp)` tensor.

    Returns:
      - `selected`: `(B, budget)` long indices
      - `remaining_amb`: `(B, budget)` int remaining compatible competitors
    """
    bs, n_pts, m_comp = dist_comp.shape
    k_eff = min(budget, n_pts)
    reject = dist_comp > tau  # (B, N_pts, M_comp) bool
    uncovered = torch.ones((bs, m_comp), dtype=torch.bool, device=dist_comp.device)
    used = torch.zeros((bs, n_pts), dtype=torch.bool, device=dist_comp.device)
    margin = 1e-4 * torch.tanh(dist_comp.mean(dim=-1) / max(tau, 1e-6))

    selected = torch.empty((bs, k_eff), dtype=torch.long, device=dist_comp.device)
    remaining = torch.empty((bs, k_eff), dtype=torch.int32, device=dist_comp.device)
    batch_idx = torch.arange(bs, device=dist_comp.device)

    for step in range(k_eff):
        # gains: (B, N_pts)
        gains = (reject & uncovered[:, None, :]).sum(dim=-1).to(torch.float32) + margin
        gains = gains.masked_fill(used, -1e9)
        best = gains.argmax(dim=-1)
        selected[:, step] = best
        used[batch_idx, best] = True
        uncovered = uncovered & (~reject[batch_idx, best])
        remaining[:, step] = uncovered.sum(dim=-1).to(torch.int32)

    return selected, remaining
