"""Shared perturbations for paired comparisons (plan: "shared test inputs and
perturbations for paired comparisons").
"""
from __future__ import annotations

import torch


def gaussian_noise(x: torch.Tensor, scale: float, generator=None) -> torch.Tensor:
    return x + scale * torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)


def point_dropout(x: torch.Tensor, ratio: float, generator=None) -> torch.Tensor:
    """Drop a fraction of points by replacing them with the centroid (keeps shape)."""
    B, N, D = x.shape
    keep = torch.rand(B, N, device=x.device, generator=generator) > ratio
    centroid = x.mean(dim=1, keepdim=True)
    return torch.where(keep.unsqueeze(-1), x, centroid)


def outliers(x: torch.Tensor, ratio: float, scale: float = 3.0, generator=None) -> torch.Tensor:
    B, N, D = x.shape
    mask = torch.rand(B, N, device=x.device, generator=generator) < ratio
    noise = scale * torch.randn(B, N, D, device=x.device, generator=generator)
    return torch.where(mask.unsqueeze(-1), x + noise, x)


def occlusion(x: torch.Tensor, ratio: float, generator=None) -> torch.Tensor:
    """Remove points on one side of a random plane (crop), replaced by centroid."""
    B, N, D = x.shape
    d = torch.randn(B, D, device=x.device, generator=generator)
    d = d / d.norm(dim=-1, keepdim=True)
    proj = torch.einsum("bnd,bd->bn", x, d)
    thresh = torch.quantile(proj, ratio, dim=1, keepdim=True)
    keep = proj > thresh
    centroid = x.mean(dim=1, keepdim=True)
    return torch.where(keep.unsqueeze(-1), x, centroid)


PERTURBATIONS = {
    "gaussian": gaussian_noise,
    "dropout": point_dropout,
    "outliers": outliers,
    "occlusion": occlusion,
}
