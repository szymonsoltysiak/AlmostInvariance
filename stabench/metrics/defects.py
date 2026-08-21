"""Invariance defect, orbit defect and instance-identity preservation.

These operate on a ``canon_fn: (B,N,D) -> (B,N,D)`` that maps an input cloud to
its canonical representative.  Building such a function from any method's
:class:`~stabench.output.CanonOutput` (canonical object, pose, or frame) is done
by :func:`stabench.methods.base.as_canonical_fn`, so *every* method type is
measured on the same footing (per the plan's non-negotiable rules).
"""
from __future__ import annotations

import torch

from ..distances import pointcloud_rmsd
from ..groups import Group
from ..orbit import OrbitSolver


@torch.no_grad()
def invariance_defect(canon_fn, x: torch.Tensor, group: Group,
                      num_samples: int = 16, use_grid: bool = True,
                      max_grid_elems: int = 48,
                      generator: torch.Generator | None = None) -> dict:
    """Estimate ``Inv(f; x) = sup_g d(f(g.x), f(x))`` per example.

    The supremum is estimated over ``num_samples`` random group elements plus,
    for finite groups with a dense grid, its elements.  A very large dense grid
    (e.g. ``S_6`` has ``720`` elements) is subsampled evenly to ``max_grid_elems``
    so the estimate stays cheap when ``canon_fn`` is expensive.
    """
    c0 = canon_fn(x)
    worst = torch.zeros(x.shape[0], device=x.device)

    B = x.shape[0]

    def to_batch(elem):
        # a single group element -> batched (B, ...)
        return elem.unsqueeze(0).expand(B, *elem.shape)

    elems = []
    if use_grid and group.has_dense_grid:
        grid = group.grid(device=x.device, dtype=x.dtype)
        K = grid.shape[0]
        if K > max_grid_elems:                 # evenly subsample a huge grid
            idx = torch.linspace(0, K - 1, max_grid_elems).long()
            grid = grid[idx]
        elems = [to_batch(grid[k]) for k in range(grid.shape[0])]
    for _ in range(num_samples):
        elems.append(group.sample(B, device=x.device, dtype=x.dtype, generator=generator))

    for g in elems:
        gx = group.act(g, x)
        c = canon_fn(gx)
        worst = torch.maximum(worst, pointcloud_rmsd(c, c0))
    return {"per_example": worst, "mean": float(worst.mean()), "max": float(worst.max())}


@torch.no_grad()
def orbit_defect(canon_fn, x: torch.Tensor, group: Group) -> dict:
    """Estimate ``Orb(f; x) = d(f(x), G.x)`` per example via the orbit solver."""
    c = canon_fn(x)
    res = OrbitSolver(group).solve(c, x)
    return {"per_example": res.distance, "mean": float(res.distance.mean()),
            "max": float(res.distance.max())}


@torch.no_grad()
def identity_preservation(canon_fn, x: torch.Tensor, group: Group,
                          max_pairs: int = 32) -> dict:
    """Detect class/template collapse.

    Compares the spread of canonical outputs across *different* instances to the
    spread of the inputs (each measured modulo the group via orbit distance).  A
    ``preservation_ratio`` near 1 means identity is preserved; near 0 means the
    method collapses distinct objects to a common template.
    """
    B = min(x.shape[0], max_pairs)
    x = x[:B]
    c = canon_fn(x)
    solver = OrbitSolver(group)

    # pairwise orbit distance between object i's canonical output and object j's orbit
    def mean_cross(a, b):
        vals = []
        for i in range(B):
            others = [j for j in range(B) if j != i]
            ai = a[i:i + 1].expand(len(others), *a.shape[1:])
            bj = b[others]
            vals.append(solver.solve(ai, bj).distance)
        return torch.cat(vals).mean()

    canon_spread = mean_cross(c, x)      # C(x_i) vs orbit(x_j)
    input_spread = mean_cross(x, x)      # x_i vs orbit(x_j)
    ratio = float((canon_spread / (input_spread + 1e-8)).item())
    return {"preservation_ratio": ratio,
            "canonical_spread": float(canon_spread.item()),
            "input_spread": float(input_spread.item()),
            "collapsed": ratio < 0.1}
