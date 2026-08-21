"""SO(3) acting on 3D point clouds.

Elements are 3x3 rotation matrices of shape ``(B, 3, 3)``.
"""
from __future__ import annotations

import torch

from .base import Group
from .rotations import (
    geodesic_angle,
    is_rotation,
    project_to_so3,
    quat_to_matrix,
)


class SO3(Group):
    name = "SO3"
    point_dim = 3
    has_dense_grid = False

    def identity(self, batch=1, device=None, dtype=torch.float32):
        return torch.eye(3, device=device, dtype=dtype).expand(batch, 3, 3).clone()

    def sample(self, batch, device=None, dtype=torch.float32, generator=None):
        # Uniform (Haar) via random quaternions on S^3.
        q = torch.randn(batch, 4, device=device, dtype=dtype, generator=generator)
        return quat_to_matrix(q)

    def compose(self, g, h):
        return torch.bmm(g, h)

    def inverse(self, g):
        return g.transpose(-1, -2)

    def act(self, g, x):
        # x: (B, N, 3) -> (R x_i) for each point
        return torch.bmm(x, g.transpose(-1, -2))

    def distance(self, g, h):
        return geodesic_angle(g, h)

    def grid(self, n, device=None, dtype=torch.float32):
        """Quasi-uniform coarse grid via super-Fibonacci sampling of quaternions.

        Not exhaustive (``has_dense_grid`` is ``False``); intended only as an
        initialisation for the orbit solver's local refinement.
        """
        i = torch.arange(n, device=device, dtype=dtype)
        phi = torch.sqrt(torch.tensor(2.0, device=device, dtype=dtype))
        psi = torch.tensor(1.533751168755204288118041, device=device, dtype=dtype)
        s = i + 0.5
        t = s / n
        r = torch.sqrt(t)
        R = torch.sqrt(1 - t)
        alpha = 2 * torch.pi * s / phi
        beta = 2 * torch.pi * s / psi
        q = torch.stack([r * torch.sin(alpha), r * torch.cos(alpha),
                         R * torch.sin(beta), R * torch.cos(beta)], dim=-1)
        return quat_to_matrix(q)

    def validate(self, g, tol=1e-4):
        return is_rotation(g, tol=tol)

    # exposed for methods/metrics that need to repair arbitrary matrices
    project = staticmethod(project_to_so3)
