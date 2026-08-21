"""Rotation conversions and projections used by SO(2)/SO(3).

All helpers are batched and differentiable where noted.  These are covered by
unit tests (rotation round-trips, determinant, orthogonality).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


# --- 2D --------------------------------------------------------------------
def rot2d(theta: torch.Tensor) -> torch.Tensor:
    """Angle ``(B,)`` -> rotation matrix ``(B, 2, 2)``."""
    c, s = torch.cos(theta), torch.sin(theta)
    row0 = torch.stack([c, -s], dim=-1)
    row1 = torch.stack([s, c], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def wrap_angle(theta: torch.Tensor) -> torch.Tensor:
    """Wrap to ``(-pi, pi]``."""
    return torch.remainder(theta + torch.pi, 2 * torch.pi) - torch.pi


# --- 6D representation (Zhou et al.) ---------------------------------------
def ortho6d_to_matrix(ortho6d: torch.Tensor) -> torch.Tensor:
    """Continuous 6D representation ``(B, 6)`` -> ``SO(3)`` matrix ``(B, 3, 3)``.

    Columns are ``[x, y, z]``; matches ``common.utils`` convention so the old
    experiments' learned models can be wrapped without retraining.
    """
    x_raw = ortho6d[:, 0:3]
    y_raw = ortho6d[:, 3:6]
    x = F.normalize(x_raw, dim=-1)
    dot = torch.sum(x * y_raw, dim=-1, keepdim=True)
    y = F.normalize(y_raw - dot * x, dim=-1)
    z = torch.cross(x, y, dim=-1)
    return torch.stack((x, y, z), dim=-1)


# --- quaternions -----------------------------------------------------------
def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """Unit quaternion ``(B, 4)`` (w, x, y, z) -> rotation matrix ``(B, 3, 3)``."""
    q = F.normalize(q, dim=-1)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    B = q.shape[0]
    R = torch.empty(B, 3, 3, device=q.device, dtype=q.dtype)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def axis_angle_to_matrix(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Axis ``(B, 3)`` and angle ``(B,)`` -> rotation matrix via Rodrigues."""
    axis = F.normalize(axis, dim=-1)
    B = axis.shape[0]
    K = torch.zeros(B, 3, 3, device=axis.device, dtype=axis.dtype)
    K[:, 0, 1] = -axis[:, 2]; K[:, 0, 2] = axis[:, 1]
    K[:, 1, 0] = axis[:, 2];  K[:, 1, 2] = -axis[:, 0]
    K[:, 2, 0] = -axis[:, 1]; K[:, 2, 1] = axis[:, 0]
    I = torch.eye(3, device=axis.device, dtype=axis.dtype).expand(B, 3, 3)
    s = torch.sin(angle).view(B, 1, 1)
    c = torch.cos(angle).view(B, 1, 1)
    return I + s * K + (1 - c) * torch.bmm(K, K)


# --- projection & distance -------------------------------------------------
def project_to_so3(M: torch.Tensor) -> torch.Tensor:
    """Nearest special-orthogonal matrix to ``M`` (``B, 3, 3``) in Frobenius norm.

    Uses SVD and flips the last singular vector if ``det < 0`` so the result is
    a proper rotation (``det = +1``).
    """
    U, _, Vh = torch.linalg.svd(M)
    d = torch.det(torch.bmm(U, Vh))
    D = torch.eye(3, device=M.device, dtype=M.dtype).expand(M.shape[0], 3, 3).clone()
    D[:, 2, 2] = d
    return torch.bmm(torch.bmm(U, D), Vh)


def geodesic_angle(R1: torch.Tensor, R2: torch.Tensor) -> torch.Tensor:
    """Geodesic distance on ``SO(3)`` in **radians**, shape ``(B,)``."""
    Rrel = torch.bmm(R1, R2.transpose(-1, -2))
    tr = Rrel.diagonal(dim1=-2, dim2=-1).sum(-1)
    cos = torch.clamp((tr - 1) / 2, -1.0, 1.0)
    return torch.arccos(cos)


def is_rotation(R: torch.Tensor, tol: float = 1e-4) -> torch.Tensor:
    """Boolean mask ``(B,)``: ``R^T R = I`` and ``det R = +1`` within ``tol``."""
    if R.dim() == 2:
        R = R.unsqueeze(0)
    n = R.shape[-1]
    I = torch.eye(n, device=R.device, dtype=R.dtype).expand_as(R)
    orth = torch.linalg.matrix_norm(torch.bmm(R.transpose(-1, -2), R) - I) < tol
    det_ok = (torch.det(R) - 1.0).abs() < tol
    return orth & det_ok
