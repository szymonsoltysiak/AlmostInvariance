"""Relaxed / collapsed canonicalizations (Sec. 6, 9).

These trade orbit fidelity or frame rigidity for continuity:

* :class:`SO2SoftCollapse` -- Construction 9.6: exact away from Sigma, collapses
  to 0 near it (cutoff construction).
* :class:`SO3RelaxedFrame` -- unconstrained matrix output that shrinks near the
  singular set instead of jumping (Warning 9.12 alternative (b)).
* :class:`SoftSort` -- differentiable permutation with temperature (Sec 9.3).
"""
from __future__ import annotations

import torch

from ..groups.rotations import rot2d
from ..output import CanonOutput
from .base import CanonMethod


def cutoff(s: torch.Tensor, t: float) -> torch.Tensor:
    """Continuous cutoff ``chi(s/t)`` with ``chi=0`` for ``s<=t``, ``1`` for ``s>=2t``.

    Smooth (C^1) Hermite ramp on ``[t, 2t]`` (Construction 6.2).
    """
    u = (s / t - 1.0).clamp(0.0, 1.0)               # 0 at s=t, 1 at s=2t
    return u * u * (3 - 2 * u)


class SO2SoftCollapse(CanonMethod):
    name = "SO2-soft-collapse"
    produces = ("canonical", "frame")

    def __init__(self, t: float = 0.1):
        self.t = t

    def __call__(self, x):
        xc = x - x.mean(dim=1, keepdim=True)
        w = (xc ** 2).sum(dim=-1, keepdim=True)
        m = (xc * w).sum(dim=1)
        m_norm = m.norm(dim=-1)
        theta = torch.atan2(m[:, 1], m[:, 0])
        chi = cutoff(m_norm, self.t)                 # (B,)
        frame = chi.view(-1, 1, 1) * rot2d(-theta)   # collapses near Sigma
        canonical = torch.bmm(xc, frame.transpose(-1, -2))
        return CanonOutput(
            canonical=canonical, frame=frame,
            raw={"moment_norm": m_norm, "cutoff": chi},
            diagnostics={"collapse_factor": chi, "near_singular": (m_norm < self.t)},
        )


class SO3RelaxedFrame(CanonMethod):
    """Unconstrained SO(3)-style frame that softens sign/degeneracy via tanh.

    Follows ``common.soft_baselines.soft_frame_so3``: the basis vectors shrink
    (norm -> 0, det -> 0) near degeneracies rather than flipping.  Output frame
    is deliberately non-orthogonal so rigidity metrics expose the collapse.
    """
    name = "SO3-relaxed"
    produces = ("canonical", "frame")

    def __init__(self, epsilon: float = 0.05):
        self.epsilon = epsilon

    def __call__(self, x):
        xc = x - x.mean(dim=1, keepdim=True)
        U, S, _ = torch.linalg.svd(xc.transpose(1, 2))    # U: (B,3,3)
        proj = torch.bmm(xc, U)
        skew = (proj ** 3).mean(dim=1)                    # (B,3)
        weights = torch.tanh(skew / self.epsilon)
        soft_U = U * weights.unsqueeze(1)                 # scaled columns
        frame = soft_U.transpose(-1, -2)
        canonical = torch.bmm(xc, frame.transpose(-1, -2))
        return CanonOutput(
            canonical=canonical, frame=frame,
            raw={"singular_values": S, "orientation_weights": weights},
            diagnostics={"min_abs_weight": weights.abs().min(dim=-1).values},
        )


class SoftSort(CanonMethod):
    """Differentiable soft sorting via a temperature-controlled permutation matrix.

    Produces a doubly-stochastic (relaxed) permutation ``P`` and the relaxed
    canonical cloud ``P x``.  As ``tau -> 0`` it approaches hard sorting; its
    Lipschitz constant grows like ``1/tau`` (a controllable stand-in for the
    accuracy/stability knob).
    """
    name = "Sn-soft-sort"
    produces = ("canonical", "frame")

    def __init__(self, tau: float = 0.1, score_fn=None):
        self.tau = tau
        self.score_fn = score_fn or (lambda x: x[..., 0])

    def __call__(self, x):
        scores = self.score_fn(x)                    # (B, n)
        B, n = scores.shape
        srt, _ = torch.sort(scores, dim=-1, descending=True)
        # P[i,j] = softmax_j(-|sort_i - score_j| / tau)  (SoftSort, Prillo & Eisenschlos)
        pairwise = -(srt.unsqueeze(-1) - scores.unsqueeze(-2)).abs() / self.tau
        P = torch.softmax(pairwise, dim=-1)          # (B, n, n) doubly-stochastic-ish
        canonical = torch.bmm(P, x)
        return CanonOutput(
            canonical=canonical, frame=P,
            raw={"scores": scores, "perm_matrix": P},
            diagnostics={"row_entropy": -(P.clamp_min(1e-9) * P.clamp_min(1e-9).log()).sum(-1).mean(-1),
                         "temperature": torch.full((B,), self.tau, device=x.device)},
        )
