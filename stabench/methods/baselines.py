"""No-canonicalization and learned-model wrapper baselines."""
from __future__ import annotations

import torch

from ..groups import Group
from ..groups.rotations import ortho6d_to_matrix
from ..output import CanonOutput
from .base import CanonMethod


class NoCanon(CanonMethod):
    """Identity: returns the input unchanged.

    Perfectly stable (sensitivity 1, orbit defect 0) but *not* invariant --
    ``f(g.x) = g.x != f(x)``.  The reference point of the Pareto frontier.
    """
    name = "no-canon"
    produces = ("canonical",)

    def __call__(self, x):
        xc = x - x.mean(dim=1, keepdim=True)
        return CanonOutput(canonical=xc)


class LearnedPose6D(CanonMethod):
    """Wrap a network that regresses a 6D rotation (Exp 3 PointNet).

    Exposes the raw 6D vector *and* the Gram-Schmidt-projected SO(3) frame so the
    audit can compare pre/post-projection outputs (plan: "Record outputs before
    and after projection to SO(3)").
    """
    name = "learned-hard-6d"
    produces = ("canonical", "frame", "pose")

    def __init__(self, net, group: Group):
        self.net = net
        self.group = group

    def __call__(self, x):
        raw6d = self.net(x)
        R = ortho6d_to_matrix(raw6d)
        xc = x - x.mean(dim=1, keepdim=True)
        canonical = torch.bmm(xc, R.transpose(-1, -2))
        return CanonOutput(
            canonical=canonical, frame=R, pose=R,
            raw={"raw_6d": raw6d, "pre_projection": raw6d},
            diagnostics={"raw_norm": raw6d.norm(dim=-1)},
        )


class LearnedRelaxedMatrix(CanonMethod):
    """Wrap a network that outputs an unconstrained 3x3 matrix (Exp 3.2).

    Keeps the raw matrix so rigidity metrics can detect geometric collapse.
    """
    name = "learned-relaxed"
    produces = ("canonical", "frame")

    def __init__(self, net, group: Group):
        self.net = net
        self.group = group

    def __call__(self, x):
        M = self.net(x)                              # (B, 3, 3), not orthogonal
        xc = x - x.mean(dim=1, keepdim=True)
        canonical = torch.bmm(xc, M.transpose(-1, -2))
        return CanonOutput(
            canonical=canonical, frame=M,
            raw={"raw_matrix": M},
            diagnostics={"frobenius_norm": M.reshape(M.shape[0], -1).norm(dim=-1)},
        )
