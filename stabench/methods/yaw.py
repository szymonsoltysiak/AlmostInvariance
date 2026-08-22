"""Yaw canonicalization methods for real LiDAR objects (plan §4.3, §2C-2G).

The nuisance group is rotation about the vertical axis.  These are the same
mechanisms the benchmark already compares on synthetic data, instantiated for
3D ground-plane objects:

* :class:`YawPCAHard`      -- hard deterministic selector (§2C)
* :class:`YawRelaxedFrame` -- relaxed/collapsing frame (§2D)
* :class:`YawGroupAveraging` -- group averaging with honest compute accounting (§2G)

Finite and probability frames come from the existing
:class:`~stabench.methods.probabilistic.FiniteFrame` /
:class:`~stabench.methods.probabilistic.BoltzmannFrame` used with the
:class:`~stabench.groups.rotation_groups.Yaw` group, so no new code is needed
for §2E/§2F.
"""
from __future__ import annotations

import torch

from ..groups.rotation_groups import Yaw
from ..output import CanonOutput
from .base import CanonMethod
from .soft import cutoff


def _horizontal_frame(x: torch.Tensor):
    """Leading horizontal principal axis and the quantities the plan wants kept.

    Returns ``(axis (B,2), s_yaw (B,), m3 (B,), eigenvalues (B,2))`` where
    ``m3`` is the third moment along the *unoriented* axis -- the statistic the
    180-degree sign rule uses, and therefore the statistic whose vanishing makes
    that rule undefined.
    """
    xy = x[..., :2]
    xc = xy - xy.mean(dim=1, keepdim=True)
    C = torch.bmm(xc.transpose(1, 2), xc)
    e, V = torch.linalg.eigh(C)                     # ascending
    axis = V[..., -1]                                # (B,2) leading eigenvector
    l2, l1 = e[:, 0], e[:, 1]
    s_yaw = (l1 - l2) / (l1 + l2 + 1e-12)
    proj = torch.einsum("bnd,bd->bn", xc, axis)
    m3 = (proj ** 3).sum(dim=1)
    return axis, s_yaw, m3, torch.stack([l1, l2], dim=-1)


class YawPCAHard(CanonMethod):
    """Hard yaw canonicalization: align the leading horizontal axis to +x.

    Two documented deterministic choices, each with its own singular set:

    1. **Axis choice.** The leading horizontal eigenvector is undefined when
       ``lambda_1 = lambda_2`` (a horizontally isotropic object), i.e. when
       ``s_yaw -> 0``.
    2. **Sign choice.** An eigenvector is only defined up to sign, so the
       180-degree ambiguity is resolved by requiring the third moment along the
       axis to be positive.  That rule is itself undefined when the third moment
       vanishes -- a symmetric silhouette, which is exactly what a car viewed
       from the side approximately is.

    Both statistics are recorded, and so is the **raw angle before wrapping**:
    the plan requires it (§4.3) because a tear shows up as a jump in the raw
    angle that wrapping would disguise as a small change.
    """

    name = "yaw-hard-pca"
    produces = ("canonical", "pose", "frame")

    def __init__(self, sign_rule: str = "third_moment"):
        assert sign_rule in ("third_moment", "none")
        self.sign_rule = sign_rule
        self.group = Yaw()

    def __call__(self, x):
        axis, s_yaw, m3, eig = _horizontal_frame(x)
        # raw axis angle, defined only mod pi (eigenvector sign ambiguity)
        theta_raw = torch.atan2(axis[:, 1], axis[:, 0])
        if self.sign_rule == "third_moment":
            flip = (m3 < 0)
            sign = torch.where(flip, -torch.ones_like(m3), torch.ones_like(m3))
            oriented = axis * sign.unsqueeze(-1)
        else:
            flip = torch.zeros_like(m3, dtype=torch.bool)
            oriented = axis
        theta = torch.atan2(oriented[:, 1], oriented[:, 0])
        # canonical cloud: rotate by -theta about z
        canonical = self.group.act(-theta, x - x.mean(dim=1, keepdim=True))
        return CanonOutput(
            canonical=canonical, pose=theta, frame=self.group.matrix(-theta),
            raw={"theta_raw_unwrapped": theta_raw, "theta_oriented": theta,
                 "third_moment": m3, "horizontal_eigenvalues": eig,
                 "axis": axis},
            diagnostics={"s_yaw": s_yaw, "sign_flipped": flip,
                         "abs_third_moment": m3.abs(),
                         "near_singular_axis": s_yaw < 1e-3},
        )


class YawRelaxedFrame(CanonMethod):
    """Relaxed yaw frame that **collapses** instead of jumping (§2D).

    Multiplies the horizontal rotation block by a continuous cutoff of a chosen
    degeneracy channel: away from that singular stratum it is the exact hard
    frame, and as the channel score goes to zero the horizontal block shrinks to
    zero.  The output is therefore continuous, but it is no longer a rotation --
    ``sigma_min`` and ``|det|`` go to zero.

    That is the trade the paper predicts, and it is why rigidity must always be
    reported next to sensitivity (§22): a frame that has collapsed to zero has a
    wonderful sensitivity number and has simply stopped estimating a pose.

    ``channel`` selects **which** stratum the relaxation protects against:

    * ``"eigengap"`` -- the textbook choice, ``s_yaw = (l1-l2)/(l1+l2)``;
    * ``"sign"``     -- the normalized third moment, i.e. the 180-degree sign rule;
    * ``"joint"``    -- the minimum of the two, protecting against either.

    The choice matters and is not cosmetic.  Real LiDAR vehicles have large
    eigengaps but nearly symmetric silhouettes, so their canonicalization tears
    through the **sign** channel; an eigengap-cutoff relaxation never activates
    and provides no protection at all against the failure that actually occurs.
    Getting this wrong would understate what relaxation can do, so all three are
    available and the experiments compare them.
    """

    name = "yaw-relaxed"
    produces = ("canonical", "frame")
    CHANNELS = ("eigengap", "sign", "joint")

    def __init__(self, t: float = 0.05, channel: str = "eigengap"):
        assert channel in self.CHANNELS, channel
        self.t = t
        self.channel = channel
        self.name = f"yaw-relaxed-{channel}"
        self.group = Yaw()

    def _score(self, x, s_yaw, m3):
        if self.channel == "eigengap":
            return s_yaw
        xy = x[..., :2]
        xc = xy - xy.mean(dim=1, keepdim=True)
        C = torch.bmm(xc.transpose(1, 2), xc)
        _, V = torch.linalg.eigh(C)
        proj = torch.einsum("bnd,bd->bn", xc, V[:, :, -1])
        s_sign = (proj ** 3).sum(dim=1).abs() / ((proj.abs() ** 3).sum(dim=1) + 1e-12)
        s_sign = s_sign.clamp(0, 1)
        if self.channel == "sign":
            return s_sign
        return torch.minimum(s_yaw, s_sign)

    def __call__(self, x):
        axis, s_yaw, m3, eig = _horizontal_frame(x)
        sign = torch.where(m3 < 0, -torch.ones_like(m3), torch.ones_like(m3))
        theta = torch.atan2(axis[:, 1] * sign, axis[:, 0] * sign)
        score = self._score(x, s_yaw, m3)
        chi = cutoff(score, self.t)                        # 0 near Sigma, 1 away
        R = self.group.matrix(-theta)
        frame = R.clone()
        frame[:, :2, :2] = chi.view(-1, 1, 1) * R[:, :2, :2]
        xc = x - x.mean(dim=1, keepdim=True)
        canonical = torch.bmm(xc, frame.transpose(-1, -2))
        return CanonOutput(
            canonical=canonical, frame=frame,
            raw={"theta_oriented": theta, "cutoff": chi, "third_moment": m3,
                 "cutoff_score": score},
            diagnostics={"s_yaw": s_yaw, "cutoff_channel_score": score,
                         "collapse_factor": chi,
                         "near_singular": score < self.t},
        )


class YawGroupAveraging(CanonMethod):
    """Coordinate group averaging over a yaw grid (§2G) -- a degenerate corner.

    Produces ``(1/K) sum_k g_k^{-1}.x``.  This is exactly invariant (up to grid
    resolution) and perfectly stable, and it destroys **all** horizontal
    information: averaging each point over a full circle of rotations sends it
    to the axis, so the horizontal variance collapses to zero, not merely to a
    blurred car.

    It is retained deliberately as the extreme corner of the Pareto plane --
    perfect invariance, perfect stability, zero identity -- which is exactly the
    trade the paper claims cannot be escaped.  It is **not** how group averaging
    should be used in practice: averaging must be applied to an invariant-valued
    *function*, not to the coordinates.  See :class:`GroupAveragedModel` for the
    usable form, which is what the downstream experiments compare against.

    ``n_group_evals`` is recorded so its invariance is never compared against a
    single-forward method as if it were free.
    """

    name = "yaw-group-average"
    produces = ("canonical",)

    def __init__(self, grid_size: int = 36):
        self.grid_size = grid_size
        self.group = Yaw()

    def __call__(self, x):
        B = x.shape[0]
        xc = x - x.mean(dim=1, keepdim=True)
        grid = self.group.grid(self.grid_size, device=x.device, dtype=x.dtype)
        acc = torch.zeros_like(xc)
        for k in range(grid.shape[0]):
            g = grid[k].expand(B)
            acc = acc + self.group.act(self.group.inverse(g), xc)
        canonical = acc / grid.shape[0]
        return CanonOutput(
            canonical=canonical,
            raw={"grid_size": grid.shape[0]},
            diagnostics={"n_group_evals": torch.full((B,), float(grid.shape[0]),
                                                     device=x.device)},
        )


class YawIdentity(CanonMethod):
    """No symmetry treatment (§2A): centre only.

    Perfectly stable and perfectly non-invariant -- the reference corner of the
    Pareto plane.
    """

    name = "no-canon"
    produces = ("canonical",)

    def __call__(self, x):
        return CanonOutput(canonical=x - x.mean(dim=1, keepdim=True))


class GroupAveragedModel(torch.nn.Module):
    """Frame averaging of a *model* over a group grid (§2G, the usable form).

    Computes ``(1/K) sum_k f(g_k^{-1}.x)``.  Unlike coordinate averaging this
    preserves information: each ``f(g_k^{-1}.x)`` sees an undistorted object, and
    only the *outputs* are combined.  The result is invariant to the group (up to
    grid resolution) with no canonicalization decision anywhere -- so there is
    nothing to tear.

    The cost is exactly ``K`` forward passes, reported as ``n_group_evals`` so
    the accuracy-versus-compute curve the plan asks for can be drawn honestly.

    ``reduce='mean'`` suits regression targets (energies) and pooled features;
    ``reduce='logsumexp'`` is available for logit-style outputs where a smooth
    max is more appropriate than an average.
    """

    def __init__(self, model, group, grid_size: int = 12, reduce: str = "mean"):
        super().__init__()
        self.model = model
        self.group = group
        self.grid_size = grid_size
        self.reduce = reduce
        self.n_group_evals = grid_size

    def forward(self, x):
        B = x.shape[0]
        grid = self.group.grid(self.grid_size, device=x.device, dtype=x.dtype)
        outs = []
        for k in range(grid.shape[0]):
            g = grid[k].expand(B)
            outs.append(self.model(self.group.act(self.group.inverse(g), x)))
        stacked = torch.stack(outs, dim=0)
        if self.reduce == "mean":
            return stacked.mean(dim=0)
        if self.reduce == "logsumexp":
            return torch.logsumexp(stacked, dim=0) - torch.log(
                torch.tensor(float(stacked.shape[0]), device=x.device))
        raise ValueError(self.reduce)
