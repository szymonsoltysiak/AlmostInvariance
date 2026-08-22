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


def sensor_occlusion(x: torch.Tensor, alpha: float, sensor=None,
                    generator=None, return_mask: bool = False):
    """Remove points hidden behind an occluder, as a real sensor would.

    The plan (§9) asks for "simulated sensor occlusion rather than random IID
    dropout", and the distinction matters: IID dropout thins a cloud uniformly
    and leaves its covariance (and therefore its degeneracy score) almost
    unchanged, whereas a real occluder removes a *contiguous angular wedge* and
    so changes the object's apparent shape -- which is exactly the mechanism
    that drives a canonicalizer toward its singular set.

    ``alpha`` in ``[0, 1]`` grows the occluded azimuthal wedge from nothing to
    the whole object, as seen from ``sensor`` (default: the origin, i.e. the ego
    vehicle, since crops are stored in the object frame with the sensor at the
    box centre offset). Removed points are replaced by the centroid of the
    survivors, keeping the tensor shape fixed while not inventing geometry.
    """
    B, N, D = x.shape
    if sensor is None:
        sensor = torch.zeros(B, D, device=x.device, dtype=x.dtype)
    rel = x - sensor.unsqueeze(1)
    az = torch.atan2(rel[..., 1], rel[..., 0])                  # (B, N)
    # occlude a wedge starting at the object's own mean azimuth, so the wedge
    # always begins on the object rather than in empty space
    centre = torch.atan2(rel[..., 1].mean(dim=1), rel[..., 0].mean(dim=1))
    delta = torch.remainder(az - centre.unsqueeze(1) + torch.pi, 2 * torch.pi) - torch.pi
    # Scale the wedge to the object's OWN angular extent, not to pi: a vehicle
    # 20 m away subtends only a few degrees, so a wedge measured in absolute
    # angle would remove the entire object at even a small alpha and the sweep
    # would collapse to a single point.
    extent = delta.abs().max(dim=1, keepdim=True).values.clamp_min(1e-6)
    half_width = float(alpha) * extent
    keep = delta.abs() > half_width
    # never remove everything: keep at least a few points so scores stay defined
    too_few = keep.sum(dim=1) < 4
    if bool(too_few.any()):
        order = delta.abs().argsort(dim=1, descending=True)
        rescue = torch.zeros_like(keep)
        rescue.scatter_(1, order[:, :4], True)
        keep = torch.where(too_few.unsqueeze(1), rescue, keep)
    denom = keep.sum(dim=1, keepdim=True).clamp_min(1)
    centroid = (x * keep.unsqueeze(-1)).sum(dim=1, keepdim=True) / denom.unsqueeze(-1)
    out = torch.where(keep.unsqueeze(-1), x, centroid)
    return (out, keep) if return_mask else out


PERTURBATIONS = {
    "gaussian": gaussian_noise,
    "dropout": point_dropout,
    "outliers": outliers,
    "occlusion": occlusion,
    "sensor_occlusion": sensor_occlusion,
}
