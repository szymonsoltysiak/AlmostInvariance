"""Controlled synthetic generators with *known* degeneracy parameters.

Each generator exposes the singular-set coordinate the plan asks for
(equivariant-moment magnitude, covariance eigenvalue gap, orientation-moment
magnitude, sorting-score gap), so metrics can be conditioned on distance to
degeneracy (H3, H5).
"""
from __future__ import annotations

import torch


def so2_cloud(batch: int, n_points: int = 64, moment_scale: float = 1.0,
              noise: float = 0.0, device=None, generator=None):
    """Planar cloud whose weight-1 moment magnitude scales with ``moment_scale``.

    ``moment_scale = 0`` puts the cloud on the SO(2) singular set (symmetric).
    Returns ``(x, params)`` with ``params['moment_scale']``.
    """
    g = generator
    base = torch.randn(batch, n_points, 2, device=device, generator=g)
    base = base - base.mean(dim=1, keepdim=True)
    # inject a controlled asymmetry along a random direction -> nonzero moment
    ang = torch.rand(batch, 1, device=device, generator=g) * 2 * torch.pi
    d = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).unsqueeze(1)   # (B,1,2)
    bias = moment_scale * (torch.rand(batch, n_points, 1, device=device, generator=g) ** 2)
    x = base + bias * d
    x = x - x.mean(dim=1, keepdim=True)
    if noise:
        x = x + noise * torch.randn(x.shape, device=device, generator=g)
    return x, {"moment_scale": moment_scale, "noise": noise}


def cyclic_shape(batch: int, n: int = 3, n_points: int = 90, asym: float = 0.0,
                 noise: float = 0.0, device=None, generator=None):
    """``C_n``-symmetric shape with symmetry broken by ``asym`` (0 => on Sigma).

    Points are sampled along the edges of a regular ``n``-gon; ``asym`` stretches
    one vertex so the shape's alignment moment becomes nonzero.
    """
    g = generator
    k = torch.arange(n, device=device)
    verts = torch.stack([torch.cos(2 * torch.pi * k / n),
                         torch.sin(2 * torch.pi * k / n)], dim=-1).float()  # (n,2)
    scale = torch.ones(n, device=device)
    scale[0] = 1.0 + asym                         # break symmetry on vertex 0
    verts = verts * scale.unsqueeze(-1)
    per = n_points // n
    pts = []
    for i in range(n):
        a = verts[i]
        b = verts[(i + 1) % n]
        t = torch.linspace(0, 1, per, device=device).unsqueeze(-1)
        pts.append(a * (1 - t) + b * t)
    shape = torch.cat(pts, dim=0)                 # (~n_points, 2)
    shape = shape - shape.mean(dim=0, keepdim=True)
    x = shape.unsqueeze(0).expand(batch, *shape.shape).clone()
    # random rotation per example
    theta = torch.rand(batch, device=device, generator=g) * 2 * torch.pi
    c, s = torch.cos(theta), torch.sin(theta)
    R = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)
    x = torch.bmm(x, R.transpose(-1, -2))
    if noise:
        x = x + noise * torch.randn(x.shape, device=device, generator=g)
    return x, {"n": n, "asym": asym, "noise": noise}


def so3_cloud(batch: int, n_points: int = 256, eig_gap: float = 0.3,
              orient: float = 1.0, noise: float = 0.0, device=None, generator=None):
    """3D cloud with controllable covariance eigenvalue gap and orientation moment.

    ``eig_gap`` monotonically controls the covariance eigenvalue gap via the axis
    scales ``[1-eig_gap, 1, 1+eig_gap]`` (``eig_gap=0`` => isotropic, the
    repeated-eigenvalue singular configuration; larger => farther from Sigma).
    ``orient`` sets the odd-moment asymmetry that breaks sign ambiguity (0 =>
    vanishing orientation moment).  Random SO(3) pose is applied and returned.
    """
    g = generator
    base = torch.rand(batch, n_points, 3, device=device, generator=g) - 0.5
    eig_gap = min(float(eig_gap), 0.95)
    scales = torch.tensor([1.0 - eig_gap, 1.0, 1.0 + eig_gap], device=device)
    x = base * scales
    # orientation asymmetry: cube the coordinate to create a nonzero cubic moment
    x = x + orient * 0.1 * torch.sign(x) * (x ** 2)
    x = x - x.mean(dim=1, keepdim=True)
    # apply a random rotation
    from ..groups import SO3
    so3 = SO3()
    R = so3.sample(batch, device=device, generator=g)
    x = torch.bmm(x, R.transpose(-1, -2))
    if noise:
        x = x + noise * torch.randn(x.shape, device=device, generator=g)
    return x, {"eig_gap": eig_gap, "orient": orient, "noise": noise, "gt_rotation": R}


def permutation_points(batch: int, n: int = 6, dim: int = 3, gap: float = 0.3,
                       noise: float = 0.0, device=None, generator=None):
    """``n`` points whose scalar scores (coordinate 0) have min gap ``~gap``.

    ``gap = 0`` puts the configuration on the tie set (sorting singular set).
    """
    g = generator
    scores = torch.arange(n, device=device).float() * gap        # evenly spaced
    scores = scores - scores.mean()
    feats = torch.randn(batch, n, dim, device=device, generator=g) * 0.1
    feats[..., 0] = scores.unsqueeze(0)
    # random permutation per example
    perm = torch.argsort(torch.rand(batch, n, device=device, generator=g), dim=-1)
    x = torch.gather(feats, 1, perm.unsqueeze(-1).expand(batch, n, dim))
    if noise:
        x = x + noise * torch.randn(x.shape, device=device, generator=g)
    return x, {"n": n, "gap": gap, "noise": noise}
