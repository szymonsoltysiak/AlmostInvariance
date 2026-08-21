"""Analytic hard canonicalizations (the worked examples of Sec. 9).

These are *exact* on the regular locus and become unstable/discontinuous at the
singular set -- the deterministic side of the trade-off.
"""
from __future__ import annotations

import torch

from ..groups import Group
from ..groups.rotations import rot2d
from ..output import CanonOutput
from .base import CanonMethod

_EPS = 1e-9


class SO2MomentAlignment(CanonMethod):
    """Construction 9.4: rotate so the equivariant moment points to +x.

    Uses ``m(x)=sum_i x_i ||x_i||^2``.  The near-zero denominator ``||m||`` and
    the branch (``atan2``) are kept in ``diagnostics`` / ``raw``.
    """
    name = "SO2-hard-moment"
    produces = ("canonical", "pose", "frame")

    def __call__(self, x):
        xc = x - x.mean(dim=1, keepdim=True)
        w = (xc ** 2).sum(dim=-1, keepdim=True)
        m = (xc * w).sum(dim=1)                      # (B, 2)
        m_norm = m.norm(dim=-1)
        theta = torch.atan2(m[:, 1], m[:, 0])        # arg m(x)
        canonical = torch.bmm(xc, rot2d(-theta).transpose(-1, -2))
        return CanonOutput(
            canonical=canonical, pose=theta, frame=rot2d(-theta),
            raw={"moment": m, "moment_norm": m_norm},
            diagnostics={"denominator": m_norm, "near_singular": (m_norm < _EPS)},
        )


class CyclicMomentAlignment(CanonMethod):
    """Hard C_n alignment via a weight-1 moment (matches the triangle example).

    For an ``n``-fold symmetric shape the moment vanishes exactly at symmetry, so
    this reproduces the piecewise-constant/tearing behaviour of Experiment 2.
    """
    name = "Cn-hard-moment"
    produces = ("canonical", "pose", "frame")

    def __init__(self, n: int):
        self.n = n

    def __call__(self, x):
        xc = x - x.mean(dim=1, keepdim=True)
        w = (xc ** 2).sum(dim=-1, keepdim=True)
        m = (xc * w).sum(dim=1)
        m_norm = m.norm(dim=-1)
        theta = torch.atan2(m[:, 1], m[:, 0])
        # Choose the C_n element (a multiple of 2*pi/n) that lands the moment in
        # the fundamental domain [0, 2*pi/n).  This stays ON the discrete C_n
        # orbit and is C_n-invariant, but tears at domain boundaries / m=0.
        step = 2 * torch.pi / self.n
        k = torch.floor(theta / step)
        rot_angle = -step * k                         # a C_n group element
        canonical = torch.bmm(xc, rot2d(rot_angle).transpose(-1, -2))
        return CanonOutput(
            canonical=canonical, pose=rot_angle, frame=rot2d(rot_angle),
            raw={"moment": m, "raw_angle": theta, "branch_index": k},
            diagnostics={"denominator": m_norm, "near_singular": (m_norm < _EPS)},
        )


class PCAFrameSO3(CanonMethod):
    """Construction 9.9: ordered PCA frame oriented by odd moments.

    Discontinuous at repeated eigenvalues and vanishing orientation moments
    (its singular set).  Raw eigenvalues/gaps kept for degeneracy conditioning.
    """
    name = "SO3-hard-pca"
    produces = ("canonical", "frame", "pose")

    def __call__(self, x):
        xc = x - x.mean(dim=1, keepdim=True)
        B, N, _ = xc.shape
        cov = torch.bmm(xc.transpose(1, 2), xc) / N
        e, V = torch.linalg.eigh(cov)                # ascending
        idx = torch.argsort(e, dim=1, descending=True)
        V = torch.gather(V, 2, idx.unsqueeze(1).expand(-1, 3, -1))
        e_sorted = torch.gather(e, 1, idx)

        # orient each axis by the sign of the cubic moment (odd moment)
        proj = torch.bmm(xc, V)                      # (B, N, 3)
        moments = (proj ** 3).mean(dim=1)            # (B, 3)
        signs = torch.sign(moments)
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        V = V * signs.unsqueeze(1)
        # enforce det = +1 by scaling the last column (non-inplace for autograd)
        det_sign = torch.sign(torch.det(V))          # (B,)
        col_scale = torch.stack(
            [torch.ones_like(det_sign), torch.ones_like(det_sign), det_sign], dim=-1)
        V = V * col_scale.unsqueeze(1)               # scale column 2 by det_sign

        frame = V.transpose(-1, -2)                  # rows = axes
        canonical = torch.bmm(xc, frame.transpose(-1, -2))
        gaps = e_sorted[:, :-1] - e_sorted[:, 1:]
        return CanonOutput(
            canonical=canonical, frame=frame, pose=frame,
            raw={"eigenvalues": e_sorted, "orientation_moments": moments},
            diagnostics={"min_eig_gap": gaps.min(dim=-1).values,
                         "min_abs_moment": moments.abs().min(dim=-1).values},
        )


class HardSorting(CanonMethod):
    """Construction 9.15: sort rows by a scalar score. Discontinuous across ties.

    ``score_fn(x) -> (B, n)``; defaults to the first coordinate.
    """
    name = "Sn-hard-sort"
    produces = ("canonical", "pose")

    def __init__(self, group: Group, score_fn=None):
        self.group = group
        self.score_fn = score_fn or (lambda x: x[..., 0])

    def __call__(self, x):
        scores = self.score_fn(x)                    # (B, n)
        srt, perm = torch.sort(scores, dim=-1)
        canonical = self.group.act(perm, x)
        gaps = srt[:, 1:] - srt[:, :-1]
        return CanonOutput(
            canonical=canonical, pose=perm,
            raw={"scores": scores},
            diagnostics={"min_score_gap": gaps.min(dim=-1).values},
        )
