"""Frontiers: within-family defect-sensitivity curves, the Boltzmann temperature
frontier with baselines, finite-K and grid-resolution studies, and
compute-quality curves (final recommendations #3, #4, #5, #7, #8).

Everything here varies ONE method continuously (temperature / cutoff / K / grid),
so the trade-offs come from within-family sweeps rather than comparisons between
fundamentally different methods.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch

from .. import report
from ..datasets import so3_cloud
from ..datasets.symmetric_solids import symmetric_solid
from ..groups import SO3
from ..methods import (
    BoltzmannFrame, FiniteFrame, SO3RelaxedFrame, as_canonical_fn,
)
from ..methods.base import samples_weights
from ..metrics import (
    invariance_defect, mode_recall_precision, normalized_entropy, orbit_defect,
    robust_object_sensitivity, symmetry_mass, valid_coverage,
)
from ..reproducibility import RunManifest


def _sens(method, x, g, gen):
    pe = robust_object_sensitivity(as_canonical_fn(method, g), x, r=1e-2,
                                   restarts=12, generator=gen)["per_example"]
    return float(torch.quantile(pe[torch.isfinite(pe)], 0.95))


def _within_family(g, x, ref, gen, quick):
    """defect vs unified sensitivity as ONE knob varies (rec #3)."""
    fam = {}
    grid = 48 if quick else 96
    # relaxed cutoff
    fam["relaxed(eps)"] = []
    for e in ([0.01, 0.05, 0.2] if quick else [0.005, 0.01, 0.03, 0.1, 0.3, 0.6]):
        m = SO3RelaxedFrame(e)
        fam["relaxed(eps)"].append({
            "param": e, "sensitivity": _sens(m, x, g, gen),
            "orbit": orbit_defect(as_canonical_fn(m, g), x, g)["mean"],
            "invariance": invariance_defect(as_canonical_fn(m, g), x, g, generator=gen)["mean"]})
    # boltzmann temperature
    fam["boltzmann(eps)"] = []
    for e in ([0.02, 0.1, 0.5] if quick else [0.01, 0.03, 0.1, 0.3, 1.0]):
        m = BoltzmannFrame(g, ref, eps=e, grid_size=grid)
        fam["boltzmann(eps)"].append({
            "param": e, "sensitivity": _sens(m, x, g, gen),
            "orbit": orbit_defect(as_canonical_fn(m, g), x, g)["mean"],
            "invariance": invariance_defect(as_canonical_fn(m, g), x, g, generator=gen)["mean"]})
    return fam


def _boltzmann_frontier(g, gen, quick, shape="cube"):
    """Boltzmann temperature frontier on a symmetric solid, with baselines and
    ALL probability-frame metrics (rec #4, #5)."""
    x, R_gt, x0, G = symmetric_solid(shape, batch=4, device=x0_device(g), generator=gen)
    equiv = torch.einsum("bij,kjl->bkil", R_gt, G)
    S = G.shape[0]
    grid = 256 if quick else 1024
    tol = 0.35

    def measure(name, out, cost):
        s, w = samples_weights(out)
        rp = mode_recall_precision(s, w, equiv, g, tol=tol)
        sm = symmetry_mass(s, w, g, equiv, tol=tol)
        return {"name": name, "recall": float(rp["recall"].mean()),
                "precision": float(rp["precision"].mean()),
                "symmetry_mass": float(sm.mean()),
                "mass_outside": float((1 - sm).mean()),
                "normalized_entropy": float(normalized_entropy(w, w.shape[1]).mean()),
                "valid_coverage": float(valid_coverage(s, g).mean()),
                "cost_sec": cost}

    rows = []
    for e in ([0.01, 0.05, 0.2, 1.0] if quick else [0.005, 0.02, 0.05, 0.1, 0.3, 1.0]):
        t0 = time.perf_counter()
        out = BoltzmannFrame(g, x0, eps=e, grid_size=grid, metric="chamfer")(x)
        rows.append({**measure(f"boltzmann(eps={e})", out, time.perf_counter() - t0),
                     "param": e})
    # baselines
    t0 = time.perf_counter()
    rows.append({**measure("uniform", BoltzmannFrame(g, x0, eps=1e6, grid_size=grid,
                            metric="chamfer")(x), time.perf_counter() - t0), "param": "unif"})
    t0 = time.perf_counter()
    rows.append({**measure("single-pose", FiniteFrame(g, x0, k=1, grid_size=grid,
                            metric="chamfer")(x), time.perf_counter() - t0), "param": 1})
    t0 = time.perf_counter()
    rows.append({**measure(f"finite(K={S})", FiniteFrame(g, x0, k=S, grid_size=grid,
                            metric="chamfer")(x), time.perf_counter() - t0), "param": S})
    # ideal distribution: uniform on the TRUE stabilizer modes
    ideal_w = torch.full((equiv.shape[0], S), 1.0 / S, device=equiv.device)
    rp = mode_recall_precision(equiv, ideal_w, equiv, g, tol=tol)
    sm = symmetry_mass(equiv, ideal_w, g, equiv, tol=tol)
    rows.append({"name": "ideal-stabilizer", "recall": float(rp["recall"].mean()),
                 "precision": float(rp["precision"].mean()),
                 "symmetry_mass": float(sm.mean()), "mass_outside": float((1 - sm).mean()),
                 "normalized_entropy": 1.0, "valid_coverage": 1.0, "cost_sec": 0.0,
                 "param": "ideal"})
    return {"shape": shape, "stabilizer_order": S, "rows": rows}


def _grid_resolution(g, gen, quick, shape="cube"):
    """Convergence of pose-frame metrics as the group grid densifies (rec #7)."""
    x, R_gt, x0, G = symmetric_solid(shape, batch=4, device=x0_device(g), generator=gen)
    equiv = torch.einsum("bij,kjl->bkil", R_gt, G)
    tol = 0.35
    out = []
    for grid in ([128, 256] if quick else [128, 256, 512, 1024, 2048]):
        t0 = time.perf_counter()
        o = BoltzmannFrame(g, x0, eps=0.02, grid_size=grid, metric="chamfer")(x)
        cost = time.perf_counter() - t0
        s, w = samples_weights(o)
        rp = mode_recall_precision(s, w, equiv, g, tol=tol)
        inv = invariance_defect(as_canonical_fn(BoltzmannFrame(g, x0, eps=0.02,
                                grid_size=grid, metric="chamfer"), g), x, g, generator=gen)["mean"]
        out.append({"grid": grid, "recall": float(rp["recall"].mean()),
                    "precision": float(rp["precision"].mean()),
                    "invariance": inv, "cost_sec": cost})
    return {"shape": shape, "sweep": out}


def x0_device(g):
    return "cuda" if torch.cuda.is_available() else "cpu"


def run(*, seed=0, device=None, out_root="runs", quick=False):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    n = 32 if quick else 96
    cfg = dict(experiment="frontiers", seed=seed, device=device, n=n)
    man = RunManifest("frontiers", cfg, seed, root=out_root)
    gen = torch.Generator(device=device).manual_seed(seed)
    g = SO3()
    x = torch.cat([so3_cloud(n, 256, eig_gap=e, orient=1.0, noise=0.01,
                             device=device, generator=gen)[0] for e in (0.4, 0.1, 0.0)], 0)
    ref = so3_cloud(1, 256, eig_gap=0.4, orient=1.0, device=device, generator=gen)[0][0]

    fam = _within_family(g, x, ref, gen, quick)
    boltz = _boltzmann_frontier(g, gen, quick)
    gridconv = _grid_resolution(g, gen, quick)
    man.save_json({"within_family": fam, "boltzmann_frontier": boltz,
                   "grid_resolution": gridconv}, "frontiers.json")

    fig_dir = os.path.dirname(man.path("figures", ".keep"))
    # within-family defect vs sensitivity
    for fname, pts in fam.items():
        xs = [p["sensitivity"] for p in pts]
        report.plot_sequence(xs, {"orbit defect": [p["orbit"] for p in pts]},
                             os.path.join(fig_dir, f"family_{fname.split('(')[0]}.png"),
                             xlabel="unified sensitivity (p95)",
                             title=f"{fname}: orbit defect vs sensitivity")
    # boltzmann frontier: symmetry mass vs normalized entropy
    br = boltz["rows"]
    report.plot_sequence([r["normalized_entropy"] for r in br],
                         {"symmetry mass": [r["symmetry_mass"] for r in br]},
                         os.path.join(fig_dir, "boltzmann_frontier.png"),
                         xlabel="normalized entropy", title="Boltzmann: valid-mode mass vs entropy")
    # compute-quality: recall vs cost
    report.plot_sequence([r["cost_sec"] for r in gridconv["sweep"]],
                         {"recall": [r["recall"] for r in gridconv["sweep"]]},
                         os.path.join(fig_dir, "grid_recall_vs_cost.png"),
                         xlabel="cost (s)", title="Grid resolution: recall vs compute")

    # report tables
    bl = ["| config | recall | precision | sym mass | mass out | norm.ent | cost s |",
          "|---|---|---|---|---|---|---|"]
    for r in br:
        bl.append(f"| {r['name']} | {r['recall']:.3f} | {r['precision']:.3f} | "
                  f"{r['symmetry_mass']:.3f} | {r['mass_outside']:.3f} | "
                  f"{r['normalized_entropy']:.3f} | {r['cost_sec']:.3f} |")
    gl = ["| grid | recall | precision | invariance | cost s |", "|---|---|---|---|---|"]
    for r in gridconv["sweep"]:
        gl.append(f"| {r['grid']} | {r['recall']:.3f} | {r['precision']:.3f} | "
                  f"{r['invariance']:.3g} | {r['cost_sec']:.3f} |")
    body = (
        "### Boltzmann temperature frontier (cube, rec #4)\n"
        "The useful axis is **valid-mode concentration**, not recall: the uniform "
        "baseline matches recall but has near-zero symmetry mass; the `ideal-"
        "stabilizer` row is the target.\n\n" + "\n".join(bl) +
        "\n\n### Grid-resolution convergence (rec #7)\n"
        "Finite-group discretisation drives the frame invariance defect and mode "
        "recall; they converge as the grid densifies.\n\n" + "\n".join(gl) +
        "\n\nWithin-family defect-vs-sensitivity curves (rec #3): "
        "`figures/family_*.png`.  Compute-quality: `figures/grid_recall_vs_cost.png`.")
    report.write_markdown(man.path("REPORT.md"), "Frontiers", [("Results", body)])
    man.write()
    print(f"[frontiers] wrote {man.dir}")
    print("\n".join(bl))
    return man.dir
