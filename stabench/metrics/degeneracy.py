"""Degeneracy scores ``s(x)`` with ``s(x) = 0 <=> x in Sigma`` (Def. 7.1).

These are the surrogate distances to the singular set used to condition all
stability metrics (H3: instability concentrates near the singular set).  The
worked examples of the paper give the canonical choices:

* SO(2): equivariant-moment magnitude ``||m(x)||`` (Sec. 9.1);
* SO(3): covariance eigenvalue gap and orientation-moment magnitude (Sec. 9.2);
* S_n: minimum pairwise score gap (Sec. 9.3).
"""
from __future__ import annotations

import torch


@torch.no_grad()
def so2_moment_score(x: torch.Tensor) -> torch.Tensor:
    """``||m(x)||`` with the weight-1 equivariant moment ``m(x)=sum_i x_i ||x_i||^2``.

    Under ``x_i -> R x_i`` we have ``m -> R m`` (``||x_i||`` is invariant), so
    ``m`` is a genuine SO(2)-equivariant vector and vanishes exactly on the
    symmetric (singular) set.  ``x``: ``(B, N, 2)`` -> ``(B,)``.
    """
    xc = x - x.mean(dim=1, keepdim=True)
    w = (xc ** 2).sum(dim=-1, keepdim=True)      # ||x_i||^2
    m = (xc * w).sum(dim=1)                       # (B, 2)
    return m.norm(dim=-1)


@torch.no_grad()
def so3_eig_gap_score(x: torch.Tensor) -> torch.Tensor:
    """Minimum adjacent eigenvalue gap of the covariance, ``(B,)``.

    Vanishes when two principal axes become degenerate (repeated eigenvalue) --
    the primary SO(3) singular stratum.
    """
    xc = x - x.mean(dim=1, keepdim=True)
    cov = torch.bmm(xc.transpose(1, 2), xc) / x.shape[1]
    e = torch.linalg.eigvalsh(cov)               # ascending, (B, 3)
    gaps = e[:, 1:] - e[:, :-1]
    return gaps.min(dim=-1).values


@torch.no_grad()
def so3_orientation_moment_score(x: torch.Tensor) -> torch.Tensor:
    """Smallest odd (cubic) orientation moment along principal axes, ``(B,)``.

    ``m_k = sum_i (u_k . x_i)^3``; vanishing ``m_k`` is the sign-ambiguity part
    of the SO(3) singular set (Sec. 9.2).
    """
    xc = x - x.mean(dim=1, keepdim=True)
    cov = torch.bmm(xc.transpose(1, 2), xc) / x.shape[1]
    _, U = torch.linalg.eigh(cov)                # columns = eigenvectors, (B,3,3)
    proj = torch.bmm(xc, U)                       # (B, N, 3)
    m = (proj ** 3).mean(dim=1).abs()             # (B, 3)
    return m.min(dim=-1).values


@torch.no_grad()
def sorting_gap_score(scores: torch.Tensor) -> torch.Tensor:
    """Minimum pairwise score gap for permutation/sorting canonicalisation.

    ``scores``: ``(B, n)`` -> ``(B,)``.  Zero on the tie set ``Sigma``.
    """
    srt, _ = torch.sort(scores, dim=-1)
    gaps = srt[:, 1:] - srt[:, :-1]
    return gaps.min(dim=-1).values


# --- scale-normalized degeneracy scores (B.4) ------------------------------
# Dimensionless so curves are comparable across groups/domains.


@torch.no_grad()
def so2_moment_score_normalized(x: torch.Tensor) -> torch.Tensor:
    """``||m(x)|| / (sum_i ||x_i||^3)`` in ``[0, 1]`` -- moment relative to scale."""
    xc = x - x.mean(dim=1, keepdim=True)
    r = xc.norm(dim=-1)                            # (B, N)
    w = (r ** 2)
    m = (xc * w.unsqueeze(-1)).sum(dim=1).norm(dim=-1)
    denom = (r ** 3).sum(dim=1) + 1e-12
    return (m / denom).clamp(0, 1)


@torch.no_grad()
def so3_eig_gap_normalized(x: torch.Tensor) -> torch.Tensor:
    """``(lambda_min-gap) / trace(C)`` -- eigengap relative to covariance scale."""
    xc = x - x.mean(dim=1, keepdim=True)
    cov = torch.bmm(xc.transpose(1, 2), xc) / x.shape[1]
    e = torch.linalg.eigvalsh(cov)
    gap = (e[:, 1:] - e[:, :-1]).min(dim=-1).values
    tr = e.sum(dim=-1) + 1e-12
    return (gap / tr).clamp(0, 1)


@torch.no_grad()
def sorting_gap_normalized(scores: torch.Tensor) -> torch.Tensor:
    """``(s_(1)-s_(2))_min / (s_max - s_min)`` -- min gap relative to score range."""
    srt, _ = torch.sort(scores, dim=-1)
    gap = (srt[:, 1:] - srt[:, :-1]).min(dim=-1).values
    rng = (srt[:, -1] - srt[:, 0]) + 1e-12
    return (gap / rng).clamp(0, 1)


SCORES = {
    "so2_moment": so2_moment_score,
    "so3_eig_gap": so3_eig_gap_score,
    "so3_orientation": so3_orientation_moment_score,
    "sorting_gap": sorting_gap_score,
}

NORMALIZED_SCORES = {
    "so2_moment": so2_moment_score_normalized,
    "so3_eig_gap": so3_eig_gap_normalized,
    "sorting_gap": sorting_gap_normalized,
}
