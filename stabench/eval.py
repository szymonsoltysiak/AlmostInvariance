"""Full metric battery for one (method, group, inputs) triple.

Enforces the plan's non-negotiable rule: *every* method is evaluated for
invariance, orbit, identity, random/Jacobian/adversarial sensitivity, distance
to degeneracy, frame rigidity or pose uncertainty, downstream utility and cost.
Per-example arrays are retained; NaNs and failures are counted, not dropped.
"""
from __future__ import annotations

import time

import torch

from . import metrics as M
from .groups import Group
from .methods.base import (
    CanonMethod, as_canonical_fn, as_prob_fn, canonical_cloud, samples_weights,
)


def _agg(t: torch.Tensor) -> dict:
    t = t.detach()
    finite = t[torch.isfinite(t)]
    return {
        "mean": float(finite.mean()) if finite.numel() else float("nan"),
        "median": float(finite.median()) if finite.numel() else float("nan"),
        "max": float(finite.max()) if finite.numel() else float("nan"),
        "p95": float(torch.quantile(finite, 0.95)) if finite.numel() else float("nan"),
        "p99": float(torch.quantile(finite, 0.99)) if finite.numel() else float("nan"),
        "nan": int((~torch.isfinite(t)).sum()),
    }


def evaluate_method(method: CanonMethod, group: Group, x: torch.Tensor, *,
                    degeneracy_fn=None, degeneracy_fn_normalized=None,
                    sensitivity_radius: float = 1e-2,
                    inv_samples: int = 16,
                    do_jacobian: bool = True, do_adversarial: bool = True,
                    do_distributional: bool = True,
                    task_fn=None, equivalent_poses=None,
                    generator: torch.Generator | None = None) -> dict:
    """Run the metric suite; returns ``{metric: {per_example, aggregates...}}``.

    Invariance/orbit are *empirical estimates* (`estimator` metadata records
    whether the group was enumerated exactly or sampled, per B.3).
    """
    canon_fn = as_canonical_fn(method, group)
    out = method(x)                      # one representative forward (for frame/prob fields)
    result: dict = {"method": method.name, "n": int(x.shape[0]), "failures": {}}

    # -- compute accounting (B.13) -----------------------------------------
    if x.is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    _ = method(x)
    if x.is_cuda:
        torch.cuda.synchronize()
    result["cost_sec_per_batch"] = time.perf_counter() - t0
    if x.is_cuda:
        result["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 1e6
    sw = samples_weights(out)
    result["n_output_poses"] = int(sw[0].shape[1]) if sw is not None else 1
    result["nan_in_output"] = out.nan_count()

    # -- core defects (empirical estimates) --------------------------------
    exact = bool(group.has_dense_grid and getattr(group, "n", 999) <= 6)
    inv = M.invariance_defect(canon_fn, x, group, num_samples=inv_samples,
                              generator=generator)
    orb = M.orbit_defect(canon_fn, x, group)
    ident = M.identity_preservation(canon_fn, x, group)
    result["invariance_defect"] = {
        "per_example": inv["per_example"], **_agg(inv["per_example"]),
        "estimator": "exact-enumeration" if exact else "empirical-sampled",
        "n_group_samples": inv_samples, "is_upper_estimate": False}
    result["orbit_defect"] = {
        "per_example": orb["per_example"], **_agg(orb["per_example"]),
        "estimator": "exact-closed-form" if group.name in ("SO2", "SO3")
        else ("exact-enumeration" if exact else "assignment")}
    result["identity_preservation"] = ident

    # -- unified sensitivity (Dirac-embedding, comparable across ALL methods) --
    # The principal sensitivity column: gradient-free adversarial change of the
    # canonical object at fixed input radius. Works for deterministic AND grid
    # methods; report median/p95/p99/max + radius + restarts (rec #1).
    uni = M.robust_object_sensitivity(canon_fn, x, r=sensitivity_radius,
                                      restarts=16, generator=generator)
    result["unified_sensitivity"] = {"per_example": uni["per_example"], **_agg(uni["per_example"]),
                                     "radius": sensitivity_radius, "restarts": 16,
                                     "kind": "dirac_object_local"}

    # -- sensitivity (three levels, secondary diagnostics) -----------------
    rnd = M.random_sensitivity(canon_fn, x, r=sensitivity_radius, generator=generator)
    result["random_sensitivity"] = {"per_example": rnd["per_example"], **_agg(rnd["per_example"])}
    if do_jacobian:
        try:
            jac = M.jacobian_sensitivity(canon_fn, x)
            result["jacobian_sensitivity"] = {"per_example": jac["per_example"], **_agg(jac["per_example"])}
        except Exception as e:  # non-differentiable path
            result["failures"]["jacobian"] = str(e)
    if do_adversarial:
        try:
            adv = M.adversarial_sensitivity(canon_fn, x, r=sensitivity_radius, generator=generator)
            result["adversarial_sensitivity"] = {"per_example": adv["per_example"], **_agg(adv["per_example"])}
        except Exception as e:
            result["failures"]["adversarial"] = str(e)

    # -- distance to degeneracy (raw + normalized, B.4) --------------------
    if degeneracy_fn is not None:
        s = degeneracy_fn(x).detach()
        result["degeneracy_score"] = {"per_example": s, **_agg(s)}
    if degeneracy_fn_normalized is not None:
        sn = degeneracy_fn_normalized(x).detach()
        result["degeneracy_score_normalized"] = {"per_example": sn, **_agg(sn)}

    # -- frame rigidity ----------------------------------------------------
    if out.frame is not None and out.frame.shape[-1] == out.frame.shape[-2]:
        rig = M.frame_rigidity(out.frame)
        result["frame_rigidity"] = {k: {"per_example": v, **_agg(v)} for k, v in rig.items()}

    # -- pose uncertainty + distributional metrics (B.1, B.2, B.11) --------
    sw = samples_weights(out)
    if sw is not None:
        samples, weights = sw
        K = samples.shape[1]
        unc = {
            "entropy": M.pose_entropy(weights),
            "normalized_entropy": M.normalized_entropy(weights, K),
            "effective_support": M.effective_support(weights),
            "valid_coverage": M.valid_coverage(samples, group),
        }
        if equivalent_poses is not None:
            unc["symmetry_mass"] = M.symmetry_mass(samples, weights, group, equivalent_poses)
        result["pose_uncertainty"] = {k: {"per_example": v, **_agg(v)} for k, v in unc.items()}
        # B.1: per-sample fidelity vs mean blur (kept separate)
        eod = M.expected_sample_orbit_defect(samples, weights, x, group)
        result["distributional_orbit"] = {
            k: {"per_example": v, **_agg(v)} for k, v in eod.items()}
        # B.2: real sensitivity for probability frames (replaces the old nan)
        if do_distributional:
            try:
                aw = M.adversarial_wasserstein_sensitivity(
                    as_prob_fn(method), x, group, r=sensitivity_radius,
                    generator=generator)
                result["wasserstein_sensitivity"] = {
                    "per_example": aw["per_example"], **_agg(aw["per_example"]),
                    "kind": aw["kind"], "restarts": aw["restarts"]}
            except Exception as e:
                result["failures"]["wasserstein"] = str(e)

    # -- downstream utility -------------------------------------------------
    if task_fn is not None:
        util = task_fn(canon_fn(x))
        result["downstream_utility"] = util

    return result


def strip_tensors(result: dict, keep_per_example: bool = False) -> dict:
    """Return a JSON-friendly copy; drops bulky per-example arrays by default."""
    def walk(d):
        if isinstance(d, dict):
            return {k: walk(v) for k, v in d.items()
                    if keep_per_example or k != "per_example"}
        if isinstance(d, (list, tuple)):
            return [walk(v) for v in d]
        if isinstance(d, torch.Tensor):
            return d.detach().cpu().tolist()
        return d
    return walk(result)


def per_example_table(result: dict) -> dict:
    """Extract just the per-example tensors as lists, keyed by metric path."""
    table = {}
    def walk(prefix, d):
        if isinstance(d, dict):
            for k, v in d.items():
                if k == "per_example" and isinstance(v, torch.Tensor):
                    table[prefix.strip(".")] = v.detach().cpu().tolist()
                else:
                    walk(f"{prefix}{k}.", v)
    walk("", result)
    return table
