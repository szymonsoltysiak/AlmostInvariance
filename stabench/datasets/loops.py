"""Closed loops and morph paths through singular strata (Phase 2).

These generate ordered sequences of inputs so holonomy / endpoint-discrepancy
can be measured (Sec. 7.2, Example 9.18).
"""
from __future__ import annotations

import torch


def eigenvalue_loop(steps: int = 200, rho: float = 1.0, device=None):
    """Example 9.18: the symmetric matrix family ``A(phi)`` looping around the
    ``rho=0`` eigenvalue degeneracy.  Returns ``(A_seq (steps,2,2), phi (steps,))``.

    The principal eigenline has half-integer winding, so any continuous oriented
    eigenvector selection must flip sign after one loop (measurable holonomy).
    """
    phi = torch.linspace(0, 2 * torch.pi, steps, device=device)
    A = torch.stack([
        torch.stack([rho * torch.cos(phi), rho * torch.sin(phi)], dim=-1),
        torch.stack([rho * torch.sin(phi), -rho * torch.cos(phi)], dim=-1),
    ], dim=-2)
    return A, phi


def prism_morph(steps: int = 100, n_points: int = 512, w_min: float = 0.8,
                w_max: float = 1.2, device=None, generator=None):
    """Morph a box through the square-cross-section symmetric state (Exp 3).

    Width sweeps ``w_min -> w_max`` crossing the repeated-eigenvalue singular
    point at ``w = 1.0``.  Returns ``(seq (steps,N,3), widths (steps,))``.
    """
    widths = torch.linspace(w_min, w_max, steps, device=device)
    seq = torch.empty(steps, n_points, 3, device=device)
    base = torch.rand(n_points, 3, device=device, generator=generator) - 0.5
    for i, w in enumerate(widths):
        scale = torch.tensor([1.0, float(w), 0.5], device=device)
        seq[i] = base * scale
    seq = seq - seq.mean(dim=1, keepdim=True)
    return seq, widths


def rotation_loop_2d(steps: int = 360, shape=None, device=None):
    """Rotate a 2D shape a full turn (Exp 2 sweep).  ``shape``: ``(N,2)``.

    Returns ``(seq (steps,N,2), angles (steps,))``.
    """
    if shape is None:
        k = torch.arange(3, device=device)
        shape = torch.stack([torch.cos(2 * torch.pi * k / 3),
                             torch.sin(2 * torch.pi * k / 3)], dim=-1).float()
    angles = torch.linspace(0, 2 * torch.pi, steps, device=device)
    c, s = torch.cos(angles), torch.sin(angles)
    R = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)  # (steps,2,2)
    seq = torch.einsum("sij,nj->sni", R, shape)
    return seq, angles
