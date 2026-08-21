"""Refinement test: distinguish a genuine jump from a steep-but-continuous change
(B.9).

Given a canonicalizer and a parametrised loop/path, evaluate the maximum
adjacent output change ``max_i d(c(x_{i+1}), c(x_i))`` at increasing
discretisation.  Classification:

* **jump (tearing):** the max adjacent change stays bounded away from zero as the
  step size ``-> 0`` (a true discontinuity);
* **steep-continuous:** the max adjacent change decreases with step size, while
  the *quotient* ``change / step`` grows near the singularity (ill-conditioned,
  but continuous).
"""
from __future__ import annotations

import torch


def refinement_jump_test(path_fn, canon_cloud_fn, resolutions=(100, 200, 400, 800),
                         device=None) -> dict:
    """``path_fn(n) -> (seq (n,N,D), param (n,))``; ``canon_cloud_fn(seq) ->
    canonical clouds ``(n,N,D)``.  Returns per-resolution max adjacent change and
    a verdict.
    """
    from ..distances import pointcloud_rmsd
    rows = []
    for n in resolutions:
        seq, param = path_fn(n)
        c = canon_cloud_fn(seq)
        step_param = (param[1:] - param[:-1]).abs()
        change = pointcloud_rmsd(c[1:], c[:-1])
        max_change = float(change.max().item())
        # quotient of the largest change by its parameter step
        idx = int(change.argmax().item())
        quotient = float((change[idx] / (step_param[idx] + 1e-12)).item())
        rows.append({"resolution": n, "max_adjacent_change": max_change,
                     "max_change_over_step": quotient,
                     "mean_step": float(step_param.mean().item())})
    # verdict: does max adjacent change stay bounded away from 0 under refinement?
    changes = [r["max_adjacent_change"] for r in rows]
    quotients = [r["max_change_over_step"] for r in rows]
    finest, coarsest = changes[-1], changes[0]
    is_jump = finest > 0.5 * coarsest and finest > 1e-2   # persists under refinement
    quotient_grows = quotients[-1] > 2 * quotients[0]
    verdict = "jump" if is_jump else ("steep_continuous" if quotient_grows else "smooth")
    return {"per_resolution": rows, "verdict": verdict,
            "max_change_finest": finest, "max_change_coarsest": coarsest,
            "quotient_growth": quotients[-1] / (quotients[0] + 1e-12)}
