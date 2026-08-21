"""Symmetric solids with *exactly known* rotational stabilizer groups (Phase 4).

Pose ambiguity arises only for unlabeled point sets: a symmetric object's
stabilizer permutes its points, so several physical poses are indistinguishable.
Here we build point clouds as the group orbit of generic seeds, so the shape's
rotational stabilizer is exactly the chosen finite (or finely-discretised
continuous) subgroup of SO(3).  The ground-truth pose is therefore a *set*
``{R_gt · s : s ∈ Stab}`` — never a single rotation.
"""
from __future__ import annotations

import itertools

import torch

from ..groups import SO3
from ..groups.rotations import axis_angle_to_matrix


def octahedral_group(device=None, dtype=torch.float32) -> torch.Tensor:
    """The 24 rotations of the cube = signed permutation matrices with det +1."""
    mats = []
    for perm in itertools.permutations(range(3)):
        P = torch.zeros(3, 3)
        for i, j in enumerate(perm):
            P[i, j] = 1.0
        for signs in itertools.product((1.0, -1.0), repeat=3):
            M = P * torch.tensor(signs)
            if abs(torch.det(M).item() - 1.0) < 1e-6:
                mats.append(M)
    return torch.stack(mats).to(device=device, dtype=dtype)   # (24,3,3)


def _fixes_set(R, x0, tol=1e-4):
    """True if R maps the point SET x0 to itself (as a set)."""
    from ..distances import chamfer_distance
    return chamfer_distance((R @ x0.T).T.unsqueeze(0), x0.unsqueeze(0)).item() < tol


def tetrahedral_group(device=None, dtype=torch.float32) -> torch.Tensor:
    """The 12 rotations preserving a regular tetrahedron (subgroup of O)."""
    O = octahedral_group(device, dtype)
    verts = torch.tensor([[1., 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]],
                         device=device, dtype=dtype)
    keep = [O[i] for i in range(O.shape[0]) if _fixes_set(O[i], verts)]
    return torch.stack(keep)                                  # (12,3,3)


def cyclic_z_group(m: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """``m`` rotations about z (discretised SO(2)) -- cone stabilizer."""
    theta = torch.arange(m, device=device, dtype=dtype) * (2 * torch.pi / m)
    axis = torch.tensor([[0., 0., 1.]], device=device, dtype=dtype).expand(m, 3)
    return axis_angle_to_matrix(axis, theta)


def dihedral_z_group(m: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """``m`` z-rotations + those composed with a 180 deg flip about x (2m total)
    -- cylinder stabilizer (discretised D_inf)."""
    Cz = cyclic_z_group(m, device, dtype)
    flip = axis_angle_to_matrix(torch.tensor([[1., 0., 0.]], device=device, dtype=dtype),
                                torch.tensor([torch.pi], device=device, dtype=dtype))[0]
    return torch.cat([Cz, torch.matmul(Cz, flip)], dim=0)


STABILIZERS = {
    "tetrahedron": tetrahedral_group,
    "cube": octahedral_group,
    "cone": lambda **kw: cyclic_z_group(24, **kw),
    "cylinder": lambda **kw: dihedral_z_group(24, **kw),
}


def _canonical_cloud(shape: str, group: torch.Tensor, device, dtype):
    """Build a canonical (unposed) cloud whose stabilizer is exactly ``group``,
    as the union of the group orbit of a few generic seeds."""
    if shape in ("tetrahedron", "cube"):
        seeds = torch.tensor([[0.9, 0.35, 0.15], [0.2, 0.85, -0.4]],
                             device=device, dtype=dtype)
    elif shape == "cone":
        # points at decreasing radius up the z axis -> a cone silhouette
        seeds = torch.tensor([[1.0, 0.0, -0.8], [0.6, 0.0, -0.1], [0.25, 0.0, 0.6]],
                             device=device, dtype=dtype)
    else:  # cylinder
        seeds = torch.tensor([[1.0, 0.0, -0.8], [1.0, 0.0, 0.0], [1.0, 0.0, 0.8]],
                             device=device, dtype=dtype)
    # orbit of each seed under the group: {g · seed : g in G}
    pts = torch.cat([torch.einsum("kij,j->ki", group, s) for s in seeds], dim=0)
    return pts - pts.mean(0, keepdim=True)


def symmetric_solid(shape: str, batch: int = 8, device=None, generator=None,
                    dtype=torch.float32):
    """Return ``(x, R_gt, x0, stabilizer)``.

    ``x`` = posed cloud ``R_gt · x0`` ``(B,N,3)``; ``x0`` = canonical cloud
    ``(N,3)``; ``stabilizer`` = ``(|G|,3,3)`` rotation matrices fixing ``x0``.
    The equivalent ground-truth pose set is ``{R_gt · s}``.
    """
    assert shape in STABILIZERS, f"unknown shape {shape}"
    G = STABILIZERS[shape](device=device, dtype=dtype)
    x0 = _canonical_cloud(shape, G, device, dtype)
    so3 = SO3()
    R_gt = so3.sample(batch, device=device, dtype=dtype, generator=generator)
    x = torch.bmm(x0.unsqueeze(0).expand(batch, *x0.shape), R_gt.transpose(-1, -2))
    return x, R_gt, x0, G
