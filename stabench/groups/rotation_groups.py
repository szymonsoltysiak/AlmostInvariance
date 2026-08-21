"""SO(2) and its finite cyclic subgroups C_n, acting on planar point clouds.

Elements are represented by an angle tensor of shape ``(B,)`` (radians).  This
keeps composition/inversion trivial and the action a single 2x2 rotation.
"""
from __future__ import annotations

import torch

from .base import Group
from .rotations import rot2d, wrap_angle


class SO2(Group):
    name = "SO2"
    point_dim = 2
    has_dense_grid = False  # continuous group; grid is a discretisation

    def identity(self, batch=1, device=None, dtype=torch.float32):
        return torch.zeros(batch, device=device, dtype=dtype)

    def sample(self, batch, device=None, dtype=torch.float32, generator=None):
        u = torch.rand(batch, device=device, dtype=dtype, generator=generator)
        return u * 2 * torch.pi - torch.pi

    def compose(self, g, h):
        return wrap_angle(g + h)

    def inverse(self, g):
        return wrap_angle(-g)

    def act(self, g, x):
        # x: (B, N, 2); rotate each point by angle g
        R = rot2d(g)                       # (B, 2, 2)
        return torch.bmm(x, R.transpose(-1, -2))

    def distance(self, g, h):
        return wrap_angle(g - h).abs()

    def grid(self, n, device=None, dtype=torch.float32):
        return torch.linspace(-torch.pi, torch.pi, n + 1, device=device, dtype=dtype)[:-1]

    def validate(self, g, tol=1e-4):
        return torch.isfinite(g)


class Cyclic(SO2):
    """Finite cyclic group ``C_n`` embedded in ``SO(2)``.

    Sampling and the grid are restricted to the ``n`` rotations ``2*pi*k/n``.
    ``validate`` checks that an angle is (close to) such a multiple.
    """

    has_dense_grid = True

    def __init__(self, n: int):
        assert n >= 1
        self.n = n
        self.name = f"C{n}"

    def sample(self, batch, device=None, dtype=torch.float32, generator=None):
        k = torch.randint(0, self.n, (batch,), device=device, generator=generator)
        return wrap_angle(k.to(dtype) * (2 * torch.pi / self.n))

    def grid(self, n=None, device=None, dtype=torch.float32):
        k = torch.arange(self.n, device=device, dtype=dtype)
        return wrap_angle(k * (2 * torch.pi / self.n))

    def validate(self, g, tol=1e-4):
        step = 2 * torch.pi / self.n
        k = torch.round(g / step)
        return torch.isfinite(g) & ((wrap_angle(g - k * step)).abs() < tol)
