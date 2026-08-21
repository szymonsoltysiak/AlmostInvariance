"""Distances on the object space V (point clouds).

The object metric is the per-point RMSD, a genuine metric on ordered point
clouds.  Orbit distances (minimising over the group) live in ``orbit.py``.
"""
from __future__ import annotations

import torch


def pointcloud_rmsd(y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Root-mean-squared per-point distance, shape ``(B,)``.

    ``y, z``: ``(B, N, D)``.  This is the metric ``d`` on ``V`` used throughout
    the invariance/orbit definitions (Defs. 2.16-2.18 of the paper).
    """
    diff = (y - z).reshape(y.shape[0], -1)
    return torch.sqrt(torch.clamp((diff ** 2).mean(dim=-1), min=0.0))


def frobenius(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Frobenius distance between batched matrices/vectors, shape ``(B,)``."""
    diff = (a - b).reshape(a.shape[0], -1)
    return torch.linalg.norm(diff, dim=-1)


def chamfer_distance(y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Symmetric Chamfer distance between *unordered* point clouds, shape ``(B,)``.

    Correspondence-free, so it recognises symmetry: a rotation that permutes a
    symmetric object's points has Chamfer distance ~0.  Required for pose
    ambiguity (Phase 4), where points are unlabeled.  ``y, z``: ``(B, N, D)``.
    """
    d = torch.cdist(y, z)                     # (B, N, M)
    return 0.5 * (d.min(dim=2).values.mean(dim=1) + d.min(dim=1).values.mean(dim=1))
