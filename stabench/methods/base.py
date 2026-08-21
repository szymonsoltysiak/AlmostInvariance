"""Canonicalization method interface and the object-space bridge.

A method maps a batch of inputs to a :class:`~stabench.output.CanonOutput`.  The
metrics operate on canonical *clouds*, so :func:`canonical_cloud` derives one
from whichever field a method produced (object, pose, or frame).  This is what
lets a pose selector, a rigid frame and a collapsed matrix all be scored with
the same invariance/orbit/sensitivity code.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from ..groups import Group
from ..output import CanonOutput


class CanonMethod(ABC):
    name: str = "method"
    #: informal list of produced field names, for reporting
    produces: tuple = ()

    @abstractmethod
    def __call__(self, x: torch.Tensor) -> CanonOutput:
        ...


def canonical_cloud(output: CanonOutput, x: torch.Tensor, group: Group) -> torch.Tensor:
    """Return the canonical point cloud implied by ``output`` for input ``x``.

    Priority: explicit canonical object > pose selector (``C(x)=a(x)^{-1}.x``) >
    frame matrix (``C(x)_i = A x_i``).  For a collapsed/relaxed frame the frame
    application deliberately scales or shrinks the cloud, so the orbit defect
    sees the departure from the orbit.
    """
    if output.canonical is not None:
        return output.canonical
    if output.pose is not None:
        return group.act(group.inverse(output.pose), x)
    if output.frame is not None:
        xc = x - x.mean(dim=1, keepdim=True)
        return torch.bmm(xc, output.frame.transpose(-1, -2))
    raise ValueError(f"method '{getattr(output, 'name', '?')}' produced no canonicalizable field")


def as_canonical_fn(method: CanonMethod, group: Group):
    """Wrap a method as ``x -> canonical cloud`` for the metric functions."""
    def fn(x):
        return canonical_cloud(method(x), x, group)
    return fn


def samples_weights(output: CanonOutput):
    """Extract ``(pose_samples, weights)`` from a probability- or finite-frame
    output (uniform weights for a finite frame), or ``None`` if neither present."""
    if output.pose_samples is not None and output.pose_weights is not None:
        return output.pose_samples, output.pose_weights
    if output.finite_frame is not None:
        ff = output.finite_frame
        B, k = ff.shape[0], ff.shape[1]
        return ff, torch.full((B, k), 1.0 / k, device=ff.device)
    return None


def as_prob_fn(method: CanonMethod):
    """Wrap a method as ``x -> (pose_samples, weights)`` for distributional metrics."""
    def fn(x):
        return samples_weights(method(x))
    return fn
