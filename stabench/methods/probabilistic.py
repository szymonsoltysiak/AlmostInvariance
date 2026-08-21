"""Probability-valued and finite-frame canonicalizations (Sec. 8).

Instead of selecting one arbitrary pose these emit a distribution/set over the
group.  Near symmetric inputs the distribution becomes multimodal rather than
jumping -- the "uncertainty replaces tearing" mechanism (H4).
"""
from __future__ import annotations

import torch

from ..distances import chamfer_distance, pointcloud_rmsd
from ..groups import Group
from ..output import CanonOutput
from .base import CanonMethod


def _rmsd_energy(dp, ref):
    return pointcloud_rmsd(dp, ref) ** 2


def _chamfer_energy(dp, ref):
    return chamfer_distance(dp, ref) ** 2


ENERGIES = {"rmsd": _rmsd_energy, "chamfer": _chamfer_energy}


def _group_grid(group, grid_size, device, dtype):
    """Group grid capped at ``grid_size`` (evenly subsamples a huge factorial
    grid, e.g. S_n, so the per-forward loop stays bounded)."""
    try:
        g = group.grid(grid_size, device=device, dtype=dtype)
    except TypeError:
        g = group.grid(device=device, dtype=dtype)
    if g.shape[0] > grid_size:
        idx = torch.linspace(0, g.shape[0] - 1, grid_size).long()
        g = g[idx]
    return g


class BoltzmannFrame(CanonMethod):
    """Construction 8.5: ``dmu_x(g) ~ exp(-L(g^{-1}.x)/eps) dg`` on a group grid.

    The alignment energy is the (squared) distance of the de-posed cloud to a
    fixed reference.  Use ``metric='chamfer'`` for unlabeled/symmetric objects
    (Phase 4) so symmetry-equivalent poses share the minimum energy.  Outputs the
    pose samples + weights (a probability frame) and, as an invariant object, the
    frame-averaged cloud ``sum_k w_k (g_k^{-1}.x)``.
    """
    name = "boltzmann-frame"
    produces = ("canonical", "pose_samples", "pose_weights")

    def __init__(self, group: Group, reference: torch.Tensor, eps: float = 0.05,
                 grid_size: int = 64, metric: str = "rmsd"):
        self.group = group
        self.reference = reference               # (1, N, D) or (N, D)
        if self.reference.dim() == 2:
            self.reference = self.reference.unsqueeze(0)
        self.eps = eps
        self.grid_size = grid_size
        self.energy_fn = ENERGIES[metric]

    def _grid(self, device, dtype):
        return _group_grid(self.group, self.grid_size, device, dtype)

    def __call__(self, x):
        B, N, D = x.shape
        grid = self._grid(x.device, x.dtype)         # (K, ...)
        K = grid.shape[0]
        ref = self.reference.to(x.device, x.dtype)
        ginv_all = self.group.inverse(grid)          # (K, ...)

        energies = torch.empty(B, K, device=x.device)
        deposed = torch.empty(B, K, N, D, device=x.device)
        for k in range(K):
            g = ginv_all[k:k + 1].expand(B, *ginv_all.shape[1:])
            dp = self.group.act(g, x)                # g_k^{-1} . x
            deposed[:, k] = dp
            energies[:, k] = self.energy_fn(dp, ref.expand(B, N, D))

        weights = torch.softmax(-energies / self.eps, dim=-1)   # (B, K)
        canonical = (weights.unsqueeze(-1).unsqueeze(-1) * deposed).sum(dim=1)
        samples = grid.unsqueeze(0).expand(B, *grid.shape)
        return CanonOutput(
            canonical=canonical, pose_samples=samples, pose_weights=weights,
            raw={"energies": energies},
            diagnostics={"min_energy": energies.min(dim=-1).values},
        )


class FiniteFrame(CanonMethod):
    """Definition 2.13: the ``K`` lowest-energy poses as a finite frame.

    Averaging over the finite frame gives an invariant object; the set itself
    exposes symmetry-equivalent poses (Sec 9 permutation/rotation examples).
    """
    name = "finite-frame"
    produces = ("canonical", "finite_frame")

    def __init__(self, group: Group, reference: torch.Tensor, k: int = 3,
                 grid_size: int = 64, metric: str = "rmsd"):
        self.group = group
        self.reference = reference if reference.dim() == 3 else reference.unsqueeze(0)
        self.k = k
        self.grid_size = grid_size
        self.energy_fn = ENERGIES[metric]

    def _grid(self, device, dtype):
        return _group_grid(self.group, self.grid_size, device, dtype)

    def __call__(self, x):
        B, N, D = x.shape
        grid = self._grid(x.device, x.dtype)
        K = grid.shape[0]
        ref = self.reference.to(x.device, x.dtype)
        ginv_all = self.group.inverse(grid)
        energies = torch.empty(B, K, device=x.device)
        deposed = torch.empty(B, K, N, D, device=x.device)
        for k in range(K):
            g = ginv_all[k:k + 1].expand(B, *ginv_all.shape[1:])
            dp = self.group.act(g, x)
            deposed[:, k] = dp
            energies[:, k] = self.energy_fn(dp, ref.expand(B, N, D))
        topk = torch.topk(-energies, k=min(self.k, K), dim=-1).indices   # (B, k)
        frame_poses = torch.stack([grid[topk[b]] for b in range(B)], dim=0)
        sel = torch.stack([deposed[b, topk[b]] for b in range(B)], dim=0)  # (B,k,N,D)
        canonical = sel.mean(dim=1)
        return CanonOutput(
            canonical=canonical, finite_frame=frame_poses,
            raw={"energies": energies},
            diagnostics={"frame_size": torch.full((B,), min(self.k, K), device=x.device)},
        )
