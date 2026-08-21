"""Statistical aggregation: bootstrap CIs, effect sizes, tails, failure counts.

The plan forbids treating millions of per-example measurements as substitutes
for independent training runs, so ``seed_summary`` aggregates *across seeds*
while ``bootstrap_ci`` quantifies within-run sampling uncertainty.
"""
from __future__ import annotations

import numpy as np
import torch


def _np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI for the mean, returns ``(lo, mean, hi)``."""
    v = _np(values).reshape(-1)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(v.mean()), float(hi)


def tail_stats(values, quantiles=(0.5, 0.9, 0.95, 0.99, 1.0)):
    """Return the requested quantiles (worst-case tail) of ``values``."""
    v = _np(values).reshape(-1)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {f"q{q}": float("nan") for q in quantiles}
    return {f"q{q}": float(np.quantile(v, q)) for q in quantiles}


def cohens_d(a, b):
    """Standardised effect size between two samples."""
    a, b = _np(a).reshape(-1), _np(b).reshape(-1)
    na, nb = a.size, b.size
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / max(na + nb - 2, 1))
    return float((a.mean() - b.mean()) / (sp + 1e-12))


def failure_count(values, threshold=None):
    """Count non-finite (and optionally over-threshold) entries."""
    v = _np(values).reshape(-1)
    nan = int((~np.isfinite(v)).sum())
    over = int((v[np.isfinite(v)] > threshold).sum()) if threshold is not None else 0
    return {"nan": nan, "over_threshold": over, "total": int(v.size)}


def seed_summary(per_seed_means):
    """Aggregate a list of per-seed scalar means into mean +/- std and CI."""
    vals = _np(per_seed_means).reshape(-1)
    return {
        "n_seeds": int(vals.size),
        "mean": float(vals.mean()),
        "std": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
        "bootstrap_ci": bootstrap_ci(vals),
    }
