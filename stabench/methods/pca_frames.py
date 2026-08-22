"""Reference-free finite and probability frames over the PCA sign ambiguity.

Why these exist
---------------
The benchmark's existing :class:`~stabench.methods.probabilistic.FiniteFrame`
and :class:`~stabench.methods.probabilistic.BoltzmannFrame` score poses by
alignment to a fixed *reference* cloud.  That is right for a dataset of one
object shape, but molecules have varying atom counts and no common reference
exists, so a reference-based frame cannot even be constructed across SPICE.

More importantly, these are the *natural* frames for PCA canonicalization.  The
principal axes of a molecule are determined up to the sign of each axis, and
requiring ``det = +1`` leaves exactly **four** admissible rotations.  That
four-element set *is* the ambiguity a hard PCA canonicalizer resolves by fiat,
so it is precisely the right finite frame, and putting a Boltzmann distribution
on it is precisely the right probability frame.

The construction has the property the paper predicts, by design rather than by
tuning: the sign choice is made by the odd (cubic) moments along each axis, so as
those moments vanish -- the sign-degenerate stratum -- the Boltzmann weights
approach uniform over the four poses.  Entropy rises exactly where the hard
selector would tear.
"""
from __future__ import annotations

import itertools

import torch

from ..output import CanonOutput
from .base import CanonMethod

# The eight sign patterns, restricted to those giving a proper rotation.
_SIGNS = torch.tensor([s for s in itertools.product((1.0, -1.0), repeat=3)
                       if s[0] * s[1] * s[2] > 0])          # (4, 3), det = +1


def pca_axes(x: torch.Tensor):
    """Principal axes sorted by descending eigenvalue, plus cubic moments.

    Returns ``(V (B,3,3) columns=axes, eigenvalues (B,3) desc, moments (B,3))``
    where ``moments[:, a]`` is the (scale-normalised) third moment along axis
    ``a`` -- the statistic the sign rule uses.
    """
    xc = x - x.mean(dim=1, keepdim=True)
    cov = torch.bmm(xc.transpose(1, 2), xc)
    e, V = torch.linalg.eigh(cov)                      # ascending
    idx = torch.argsort(e, dim=1, descending=True)
    V = torch.gather(V, 2, idx.unsqueeze(1).expand(-1, 3, -1))
    e = torch.gather(e, 1, idx)
    # `eigh` fixes eigenvector signs arbitrarily, so after sorting the columns
    # `det(V)` may be -1.  Left uncorrected, every one of the four sign patterns
    # below (which all preserve the determinant) would be a REFLECTION rather
    # than a rotation: the poses would sit outside SO(3), `valid_coverage` would
    # fall to 1/3, and the per-sample orbit defect would be large instead of
    # zero.  Flipping the last column when needed puts V in SO(3).
    det = torch.det(V)
    flip = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
    V = torch.cat([V[:, :, :2], V[:, :, 2:] * flip.view(-1, 1, 1)], dim=2)
    proj = torch.bmm(xc, V)                             # (B,n,3)
    m3 = (proj ** 3).sum(dim=1)
    denom = (proj.abs() ** 3).sum(dim=1) + 1e-12
    return V, e, m3 / denom


def _sign_frames(V):
    """The four proper rotations obtained by flipping axis signs. ``(B,4,3,3)``."""
    B = V.shape[0]
    signs = _SIGNS.to(V.device, V.dtype)                # (4,3)
    # frame k has columns V[:, :, a] * signs[k, a]; rows-are-axes convention
    Vk = V.unsqueeze(1) * signs.view(1, 4, 1, 3)        # (B,4,3,3)
    return Vk.transpose(-1, -2)                          # rows = axes


class PCAFiniteFrame(CanonMethod):
    """The four sign-variants of the PCA frame as a finite frame (§2E).

    Averaging over the set gives an invariant object; the set itself exposes the
    ambiguity that the hard selector hides.  ``k`` may be reduced below 4 to
    trace a cost/fidelity curve, in which case the lowest-energy poses are kept
    -- which reintroduces exactly the discrete choice that tears, and the
    resulting behaviour is part of what the Pareto comparison measures.
    """

    name = "pca-finite-frame"
    produces = ("canonical", "finite_frame")

    def __init__(self, k: int = 4):
        assert 1 <= k <= 4
        self.k = k
        self.name = f"pca-finite-frame(K={k})"

    def __call__(self, x):
        V, e, m3 = pca_axes(x)
        frames = _sign_frames(V)                         # (B,4,3,3)
        signs = _SIGNS.to(x.device, x.dtype)
        # energy: prefer the orientation making the cubic moments positive
        energy = -(m3.unsqueeze(1) * signs.unsqueeze(0)).sum(-1)     # (B,4)
        if self.k < 4:
            keep = torch.topk(-energy, self.k, dim=-1).indices
            frames = torch.stack([frames[b][keep[b]] for b in range(x.shape[0])])
            energy = torch.stack([energy[b][keep[b]] for b in range(x.shape[0])])
        xc = x - x.mean(dim=1, keepdim=True)
        deposed = torch.einsum("bkij,bnj->bkni", frames, xc)
        canonical = deposed.mean(dim=1)
        return CanonOutput(
            canonical=canonical, finite_frame=frames,
            raw={"eigenvalues": e, "orientation_moments": m3, "energies": energy},
            diagnostics={"frame_size": torch.full((x.shape[0],), float(frames.shape[1]),
                                                  device=x.device),
                         "min_abs_moment": m3.abs().min(dim=-1).values},
        )


class PCABoltzmannFrame(CanonMethod):
    """Boltzmann distribution over the four PCA sign-variants (§2F).

    ``w_k ~ exp(sum_a s_ka m_a / eps)`` where ``m_a`` are the normalised cubic
    moments.  As ``eps -> 0`` this concentrates on the hard PCA choice; as the
    moments vanish it becomes uniform over the four poses, so the pose
    *uncertainty* rises precisely on the stratum where the deterministic selector
    would jump.  Nothing about that behaviour is fitted -- it follows from the
    construction.

    The invariant object returned is the weighted mean over poses, and the
    per-sample fidelity and mean blur are kept distinct by the existing
    distributional metrics (every supported pose is a genuine rotation, so the
    per-sample orbit defect is zero while the mean blur need not be).
    """

    name = "pca-boltzmann-frame"
    produces = ("canonical", "pose_samples", "pose_weights")

    def __init__(self, eps: float = 0.1):
        self.eps = eps
        self.name = f"pca-boltzmann(eps={eps})"

    def __call__(self, x):
        V, e, m3 = pca_axes(x)
        frames = _sign_frames(V)                              # (B,4,3,3)
        signs = _SIGNS.to(x.device, x.dtype)
        score = (m3.unsqueeze(1) * signs.unsqueeze(0)).sum(-1)   # (B,4)
        weights = torch.softmax(score / self.eps, dim=-1)
        xc = x - x.mean(dim=1, keepdim=True)
        deposed = torch.einsum("bkij,bnj->bkni", frames, xc)
        canonical = (weights.view(*weights.shape, 1, 1) * deposed).sum(dim=1)
        return CanonOutput(
            canonical=canonical, pose_samples=frames, pose_weights=weights,
            raw={"eigenvalues": e, "orientation_moments": m3, "scores": score},
            diagnostics={"min_abs_moment": m3.abs().min(dim=-1).values,
                         "max_weight": weights.max(dim=-1).values},
        )
