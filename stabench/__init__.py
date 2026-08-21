"""stabench -- Stable Approximate Canonicalization benchmark.

A reproducible framework measuring how canonicalization methods trade invariance,
orbit fidelity, stability, frame rigidity, uncertainty, task performance and
compute.  See EXPERIMENTS_PLAN.md and Almost_invariant_continuous_maps.pdf.
"""
from . import (
    datasets,
    distances,
    eval,
    groups,
    methods,
    metrics,
    orbit,
    perturbations,
    report,
    reproducibility,
    stats,
)
from .output import CanonOutput

__all__ = [
    "groups", "methods", "metrics", "datasets", "orbit", "distances",
    "perturbations", "eval", "stats", "report", "reproducibility", "CanonOutput",
]
__version__ = "0.1.0"
