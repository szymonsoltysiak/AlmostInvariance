"""Structured canonicalization output schema.

The plan requires that we *distinguish* the different mathematical objects a
method may return (canonical object, pose selector, rigid frame, finite frame,
probability-valued frame, task prediction) and keep raw/pre-projection outputs
visible to evaluation code.  A method fills in whichever fields it produces.

All fields are batched tensors (leading dim ``B``) or ``None``.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields

import torch


@dataclass
class CanonOutput:
    """Everything a canonicalization method may emit for a batch of inputs."""

    # The canonical representative C(x); ideally on the orbit G.x. (B, N, D)
    canonical: torch.Tensor | None = None
    # Pose selector a(x) in G (group-native representation).
    pose: torch.Tensor | None = None
    # Rigid/relaxed frame matrix A(x). (B, d, d) -- may NOT be orthogonal.
    frame: torch.Tensor | None = None
    # Finite frame: a set of poses. (B, K, ...) group-native.
    finite_frame: torch.Tensor | None = None
    # Probability-valued frame: sampled poses + weights. poses (B, K, ...), weights (B, K).
    pose_samples: torch.Tensor | None = None
    pose_weights: torch.Tensor | None = None
    # Downstream task prediction (e.g. logits, energy, force). (B, ...)
    prediction: torch.Tensor | None = None

    # Raw, pre-normalisation / pre-projection outputs kept for audit.  Any
    # normalisation, argmax, branch selection or near-zero denominator that the
    # method performs internally should be recorded here.
    raw: dict = field(default_factory=dict)
    # Numerical diagnostics: NaN counts, denominators, branch indices, etc.
    diagnostics: dict = field(default_factory=dict)

    def to(self, device) -> "CanonOutput":
        def mv(v):
            return v.to(device) if isinstance(v, torch.Tensor) else v
        kw = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, torch.Tensor):
                kw[f.name] = v.to(device)
            elif isinstance(v, dict):
                kw[f.name] = {k: mv(x) for k, x in v.items()}
            else:
                kw[f.name] = v
        return CanonOutput(**kw)

    def batch_size(self) -> int:
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, torch.Tensor):
                return v.shape[0]
        raise ValueError("empty CanonOutput")

    def nan_count(self) -> int:
        """Total non-finite entries across all tensor fields (failure tracking)."""
        total = 0
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, torch.Tensor):
                total += int((~torch.isfinite(v)).sum().item())
        return total
