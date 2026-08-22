"""Orientation canonicalization for images (plan §18).

The nuisance group is rotation of the image plane.  A histopathology patch has
no canonical up, so an orientation canonicalizer has to invent one from image
structure -- and the structure tensor it uses is degenerate exactly where the
patch is isotropic.

Rotations are applied with :func:`torch.nn.functional.grid_sample`, which is
differentiable in the angle, so the canonicalization layer can sit inside a
network and be measured the same way the point-cloud ones are.

All of these output a canonicalized *image*, so the benchmark's sensitivity
machinery applies unchanged: an image is just a tensor and the unified
Dirac-embedding estimator does not care about its shape.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..metrics.degeneracy import image_orientation_angle, image_orientation_score
from ..output import CanonOutput
from .base import CanonMethod
from .soft import cutoff


def rotate_images(img: torch.Tensor, angle: torch.Tensor,
                  padding_mode: str = "reflection") -> torch.Tensor:
    """Rotate a batch of images by per-example ``angle`` (radians).

    ``padding_mode='reflection'`` rather than zeros: filling the corners of a
    rotated tissue patch with black would itself create a strong oriented edge,
    which would contaminate the very structure-tensor statistic the experiment
    conditions on.
    """
    B = img.shape[0]
    c, s = torch.cos(angle), torch.sin(angle)
    zero = torch.zeros_like(c)
    theta = torch.stack([torch.stack([c, -s, zero], dim=-1),
                         torch.stack([s, c, zero], dim=-1)], dim=-2)  # (B,2,3)
    grid = F.affine_grid(theta, list(img.shape), align_corners=False)
    return F.grid_sample(img, grid, align_corners=False,
                         padding_mode=padding_mode)


class ImageIdentity(CanonMethod):
    """No orientation treatment (§2A) -- the stability reference."""

    name = "image-no-canon"
    produces = ("canonical",)

    def __call__(self, x):
        return CanonOutput(canonical=x)


class ImageHardOrientation(CanonMethod):
    """Hard orientation canonicalization: rotate the dominant axis to zero (§2C).

    Two singular structures, both recorded:

    * the dominant orientation is undefined when the structure tensor is
      isotropic (``s(I) -> 0``);
    * it is defined only modulo ``pi`` even away from isotropy, since an
      eigenvector has no sign, so the canonical angle is inherently ambiguous by
      a half turn.

    The raw pre-wrap angle is kept, because a tear shows up as a jump there that
    the wrapped representative would disguise.
    """

    name = "image-hard-orientation"
    produces = ("canonical", "pose")

    def __call__(self, x):
        theta = image_orientation_angle(x)
        s = image_orientation_score(x)
        canonical = rotate_images(x, -theta)
        return CanonOutput(
            canonical=canonical, pose=theta,
            raw={"theta_raw_unwrapped": theta, "coherence": s},
            diagnostics={"coherence": s, "near_singular": s < 1e-3},
        )


class ImageRelaxedOrientation(CanonMethod):
    """Relaxed orientation: rotate by a *damped* angle near isotropy (§2D).

    The applied rotation is ``chi(s) * theta`` with a continuous cutoff, so as
    the patch becomes isotropic the canonicalizer smoothly stops rotating rather
    than snapping to a meaningless axis.  The output stays a genuine image (no
    collapse is possible for a rotation of an image), so the cost here is not
    loss of rigidity but **loss of invariance**: near isotropy the method
    approaches the identity and stops canonicalizing at all.

    That makes it a useful contrast with the point-cloud relaxations, where the
    cost showed up as ``sigma_min -> 0`` instead.
    """

    name = "image-relaxed-orientation"
    produces = ("canonical", "pose")

    def __init__(self, t: float = 0.1):
        self.t = t
        self.name = f"image-relaxed-orientation(t={t})"

    def __call__(self, x):
        theta = image_orientation_angle(x)
        s = image_orientation_score(x)
        chi = cutoff(s, self.t)
        applied = chi * theta
        canonical = rotate_images(x, -applied)
        return CanonOutput(
            canonical=canonical, pose=applied,
            raw={"theta_full": theta, "cutoff": chi},
            diagnostics={"coherence": s, "collapse_factor": chi,
                         "near_singular": s < self.t},
        )


class ImageFiniteFrame(CanonMethod):
    """Finite frame of ``K`` equally spaced rotations about the canonical angle (§2E).

    Averaging the ``K`` rotated copies gives an approximately ``C_K``-invariant
    image at ``K`` times the cost.  Unlike a point cloud, averaging rotated
    *images* blurs rather than annihilating, so this traces a genuine
    fidelity/cost curve.
    """

    name = "image-finite-frame"
    produces = ("canonical", "finite_frame")

    def __init__(self, k: int = 4, about_canonical: bool = True):
        self.k = k
        self.about_canonical = about_canonical
        self.name = f"image-finite-frame(K={k})"

    def __call__(self, x):
        B = x.shape[0]
        base = (image_orientation_angle(x) if self.about_canonical
                else torch.zeros(B, device=x.device, dtype=x.dtype))
        offsets = torch.arange(self.k, device=x.device, dtype=x.dtype) \
            * (2 * math.pi / self.k)
        rot = [rotate_images(x, -(base + o)) for o in offsets]
        canonical = torch.stack(rot, dim=0).mean(dim=0)
        poses = (base.unsqueeze(1) + offsets.unsqueeze(0))
        return CanonOutput(
            canonical=canonical, finite_frame=poses,
            raw={"base_angle": base},
            diagnostics={"coherence": image_orientation_score(x),
                         "n_group_evals": torch.full((B,), float(self.k),
                                                     device=x.device)},
        )


class ImageRotationAveraging(CanonMethod):
    """Average over a full rotation grid (§2G) -- exact invariance, maximal blur.

    Perfectly ``SO(2)``-invariant up to grid resolution and perfectly stable, at
    ``K`` times the cost, and it destroys all orientation information.  Retained
    as the extreme corner of the Pareto plane.
    """

    name = "image-rotation-average"
    produces = ("canonical",)

    def __init__(self, k: int = 8):
        self.k = k
        self.name = f"image-rotation-average(K={k})"

    def __call__(self, x):
        B = x.shape[0]
        angles = torch.arange(self.k, device=x.device, dtype=x.dtype) \
            * (2 * math.pi / self.k)
        acc = torch.zeros_like(x)
        for a in angles:
            acc = acc + rotate_images(x, a.expand(B))
        return CanonOutput(
            canonical=acc / self.k,
            diagnostics={"coherence": image_orientation_score(x),
                         "n_group_evals": torch.full((B,), float(self.k),
                                                     device=x.device)},
        )


class ImageBoltzmannOrientation(CanonMethod):
    """Probability frame over orientations (§2F).

    Weights a grid of rotations by ``exp(structure-tensor alignment / eps)``, so
    the distribution concentrates on the dominant axis when one exists and
    spreads toward uniform as the patch becomes isotropic.  Pose *uncertainty*
    therefore rises exactly where the hard selector would jump, which follows
    from the construction rather than from tuning.
    """

    name = "image-boltzmann-orientation"
    produces = ("canonical", "pose_samples", "pose_weights")

    def __init__(self, eps: float = 0.1, grid_size: int = 16):
        self.eps = eps
        self.grid_size = grid_size
        self.name = f"image-boltzmann(eps={eps})"

    def __call__(self, x):
        B = x.shape[0]
        theta = image_orientation_angle(x)
        s = image_orientation_score(x)
        grid = torch.arange(self.grid_size, device=x.device, dtype=x.dtype) \
            * (2 * math.pi / self.grid_size)
        # alignment energy: cos of twice the offset, since orientation is mod pi
        offs = grid.unsqueeze(0) - theta.unsqueeze(1)            # (B,K)
        score = s.unsqueeze(1) * torch.cos(2 * offs)
        weights = torch.softmax(score / self.eps, dim=-1)
        acc = torch.zeros_like(x)
        for k in range(self.grid_size):
            acc = acc + weights[:, k].view(-1, 1, 1, 1) * \
                rotate_images(x, -grid[k].expand(B))
        return CanonOutput(
            canonical=acc, pose_samples=grid.unsqueeze(0).expand(B, -1),
            pose_weights=weights,
            raw={"theta": theta, "coherence": s},
            diagnostics={"coherence": s, "max_weight": weights.max(dim=-1).values,
                         "n_group_evals": torch.full((B,), float(self.grid_size),
                                                     device=x.device)},
        )


# --------------------------------------------------------------------------
# Exact C4 canonicalization
# --------------------------------------------------------------------------
# Rotating an image by an arbitrary angle on a finite pixel grid is NOT an exact
# group action: interpolation and corner cropping give a round-trip error of
# 17-34% of the image standard deviation at generic angles (measured).  Any
# invariance defect for continuous orientation canonicalization is therefore
# dominated by resampling rather than by the canonicalizer, which would make the
# experiment measure the wrong thing.
#
# Rotation by a multiple of 90 degrees is an exact pixel permutation -- the same
# measurement gives exactly 0.  So C4 is used as the primary group here: the
# discrete selection among four orientations is a genuine hard canonicalization
# with a genuine tear, and it is completely free of the resampling confound.
# The continuous methods above are retained as a secondary comparison, reported
# against the measured resampling floor.


def rot90_batch(img: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Rotate each image by ``k[i]`` quarter turns. Exact, no interpolation."""
    out = torch.empty_like(img)
    for q in range(4):
        m = (k % 4) == q
        if bool(m.any()):
            out[m] = torch.rot90(img[m], q, dims=(-2, -1))
    return out


def c4_scores(img: torch.Tensor) -> torch.Tensor:
    """Per-orientation alignment score for the four quarter turns. ``(B,4)``.

    Uses a signed, orientation-sensitive statistic: the mean of the horizontal
    minus vertical first-difference energy, plus a signed third-moment term that
    breaks the 180-degree tie.  Both are needed -- the energy term alone is
    invariant under a half turn, so it could only ever resolve the orientation
    modulo 180 degrees and the canonicalizer would remain two-fold ambiguous.
    """
    g = img.mean(dim=1)                                        # (B,H,W)
    out = []
    for q in range(4):
        r = torch.rot90(g, q, dims=(-2, -1))
        dx = r[:, 1:-1, 2:] - r[:, 1:-1, :-2]
        dy = r[:, 2:, 1:-1] - r[:, :-2, 1:-1]
        energy = (dx ** 2).mean(dim=(1, 2)) - (dy ** 2).mean(dim=(1, 2))
        skew = (dx ** 3).mean(dim=(1, 2))                      # breaks the half-turn tie
        out.append(energy + skew)
    return torch.stack(out, dim=-1)


def c4_degeneracy(img: torch.Tensor) -> torch.Tensor:
    """Normalised gap between the best and second-best C4 score, in ``[0,1]``.

    Zero exactly when two orientations are equally preferred -- the C4 singular
    set, where the hard selector's choice is undefined and an arbitrarily small
    perturbation flips it.
    """
    s = c4_scores(img)
    top2 = torch.topk(s, 2, dim=-1).values
    rng = s.max(dim=-1).values - s.min(dim=-1).values
    return ((top2[:, 0] - top2[:, 1]) / (rng + 1e-12)).clamp(0, 1)


class ImageC4Hard(CanonMethod):
    """Hard C4 canonicalization: pick the highest-scoring quarter turn (§2C).

    Exact -- the action is a pixel permutation, so there is no resampling floor
    to confound the measurement.  Discontinuous exactly where the top two
    orientation scores coincide, which :func:`c4_degeneracy` measures.
    """

    name = "image-c4-hard"
    produces = ("canonical", "pose")

    def __call__(self, x):
        s = c4_scores(x)
        k = s.argmax(dim=-1)
        gap = c4_degeneracy(x)
        return CanonOutput(
            canonical=rot90_batch(x, k), pose=k.to(x.dtype),
            raw={"c4_scores": s, "selected_k": k},
            diagnostics={"c4_gap": gap, "near_singular": gap < 1e-3},
        )


class ImageC4Average(CanonMethod):
    """Average over all four quarter turns (§2G): exactly ``C4``-invariant.

    Exact invariance at 4x cost, with orientation information averaged away.
    Because the action is exact here, the invariance defect really is zero rather
    than resampling-limited.
    """

    name = "image-c4-average"
    produces = ("canonical",)

    def __call__(self, x):
        acc = sum(torch.rot90(x, q, dims=(-2, -1)) for q in range(4))
        return CanonOutput(
            canonical=acc / 4.0,
            diagnostics={"c4_gap": c4_degeneracy(x),
                         "n_group_evals": torch.full((x.shape[0],), 4.0,
                                                     device=x.device)})


class ImageC4Boltzmann(CanonMethod):
    """Probability frame over the four quarter turns (§2F).

    ``w_k ~ exp(score_k / eps)``.  As the top scores converge -- the singular set
    -- the weights approach uniform, so pose uncertainty rises exactly where the
    hard selector tears.  Exact action, so no resampling confound.
    """

    name = "image-c4-boltzmann"
    produces = ("canonical", "pose_samples", "pose_weights")

    def __init__(self, eps: float = 0.05):
        self.eps = eps
        self.name = f"image-c4-boltzmann(eps={eps})"

    def __call__(self, x):
        s = c4_scores(x)
        scale = s.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        w = torch.softmax(s / (scale * self.eps), dim=-1)
        acc = sum(w[:, q].view(-1, 1, 1, 1) * torch.rot90(x, q, dims=(-2, -1))
                  for q in range(4))
        poses = torch.arange(4, device=x.device, dtype=x.dtype) \
            .unsqueeze(0).expand(x.shape[0], -1)
        return CanonOutput(
            canonical=acc, pose_samples=poses, pose_weights=w,
            raw={"c4_scores": s},
            diagnostics={"c4_gap": c4_degeneracy(x),
                         "max_weight": w.max(dim=-1).values,
                         "n_group_evals": torch.full((x.shape[0],), 4.0,
                                                     device=x.device)})
