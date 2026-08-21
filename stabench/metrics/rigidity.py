"""Frame rigidity diagnostics for matrix-valued frames ``A(x)`` (``B, d, d``).

Records exactly the quantities the plan/paper require:
``||A^T A - I||_F``, ``|det A|``, ``sigma_min``, ``sigma_max``, ``kappa`` (Sec 10.3).
"""
from __future__ import annotations

import torch


@torch.no_grad()
def frame_rigidity(A: torch.Tensor) -> dict:
    """Return per-example rigidity diagnostics for a batch of frame matrices."""
    d = A.shape[-1]
    I = torch.eye(d, device=A.device, dtype=A.dtype).expand_as(A)
    orth = torch.linalg.matrix_norm(torch.bmm(A.transpose(-1, -2), A) - I)
    det = torch.det(A)
    S = torch.linalg.svdvals(A)                    # (B, d) descending
    smax = S[:, 0]
    smin = S[:, -1]
    kappa = smax / (smin + 1e-12)
    mean_norm = A.norm(dim=1).mean(dim=-1)         # mean basis-vector length
    return {
        "orthogonality_defect": orth,   # ||A^T A - I||_F ; 0 => orthogonal
        "det": det,                     # signed determinant
        "abs_det": det.abs(),
        "sigma_min": smin,              # 0 => collapse
        "sigma_max": smax,
        "condition_number": kappa,      # blows up near collapse
        "mean_vector_norm": mean_norm,
    }
