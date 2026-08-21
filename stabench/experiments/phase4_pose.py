"""Phase 4: real pose ambiguity on symmetric solids.

Uses synthetic solids with *exactly known* rotational stabilizers (tetrahedral,
octahedral, and discretised continuous groups) so pose can be scored MODULO the
object stabiliser without forcing one arbitrary ground-truth pose.  Compares
single-pose, finite-pose and probability (Boltzmann) frames on:

* valid-pose coverage (are samples valid rotations?),
* mass on the symmetry-equivalent set,
* mode recall (did we find every equivalent pose?) and precision,
* pose entropy / effective modes,
* perturbation stability (recall drop under input noise).

The message (H4): a single-pose selector recovers only ~1/|Stab| of the
physically valid poses, while finite/probability frames recover the full
stabiliser orbit — you must not collapse to one representative.
"""
from __future__ import annotations

import os

import torch

from .. import report
from ..datasets.symmetric_solids import symmetric_solid
from ..groups import SO3
from ..methods import BoltzmannFrame, FiniteFrame
from ..metrics import (
    mode_recall_precision, normalized_entropy, pose_entropy, symmetry_mass,
    valid_coverage,
)
from ..reproducibility import RunManifest

# Which shapes have a *continuous* (not finite) stabilizer -- for those the
# group is discretised and we must not call the grid size a "stabilizer order".
CONTINUOUS = {"cylinder", "cone"}


def _samples_weights(out):
    """Extract ``(samples, weights)`` from a probability- or finite-frame output."""
    if out.pose_samples is not None:
        return out.pose_samples, out.pose_weights
    ff = out.finite_frame                          # (B, k, 3, 3)
    B, k = ff.shape[0], ff.shape[1]
    w = torch.full((B, k), 1.0 / k, device=ff.device)
    return ff, w


def run(*, seed=0, device=None, out_root="runs", quick=False,
        shapes=("tetrahedron", "cube", "cylinder", "cone")):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    batch = 4 if quick else 8
    grid = 512 if quick else 2048
    tol = 0.35
    cfg = dict(experiment="phase4_pose", seed=seed, device=device, batch=batch,
               grid=grid, tol=tol, shapes=list(shapes))
    man = RunManifest("phase4-pose", cfg, seed, root=out_root)
    gen = torch.Generator(device=device).manual_seed(seed)
    g = SO3()

    all_rows = []
    for shape in shapes:
        x, R_gt, x0, G = symmetric_solid(shape, batch=batch, device=device, generator=gen)
        stab_order = G.shape[0]
        # equivalent ground-truth poses: {R_gt · s : s in Stab}  -> (B, |G|, 3, 3)
        equiv = torch.einsum("bij,kjl->bkil", R_gt, G)

        methods = {
            "single-pose": FiniteFrame(g, x0, k=1, grid_size=grid, metric="chamfer"),
            "finite-frame": FiniteFrame(g, x0, k=stab_order, grid_size=grid, metric="chamfer"),
            "boltzmann": BoltzmannFrame(g, x0, eps=0.02, grid_size=grid, metric="chamfer"),
            # uniform baseline (fix #5): recall=1 trivially, but symmetry_mass is
            # tiny -- shows recall alone does NOT demonstrate useful multimodality.
            "uniform": BoltzmannFrame(g, x0, eps=1e6, grid_size=grid, metric="chamfer"),
        }
        for name, m in methods.items():
            out = m(x)
            s, w = _samples_weights(out)
            rp = mode_recall_precision(s, w, equiv, g, tol=tol)
            sm = symmetry_mass(s, w, g, equiv, tol=tol)
            vc = valid_coverage(s, g)
            ent = pose_entropy(w)
            # perturbation stability: recall on a noise-perturbed input
            xn = x + 0.02 * torch.randn(x.shape, device=device, generator=gen)
            sn, wn = _samples_weights(m(xn))
            rp_n = mode_recall_precision(sn, wn, equiv, g, tol=tol)
            K = s.shape[1]
            row = {
                "shape": shape, "method": name,
                # for continuous groups this is the discretised representative
                # count, NOT a finite stabilizer order (B.10)
                ("discretized_reps" if shape in CONTINUOUS else "stabilizer_order"): stab_order,
                "continuous_stabilizer": shape in CONTINUOUS,
                "mode_recall": float(rp["recall"].mean()),
                "mode_precision": float(rp["precision"].mean()),
                "symmetry_mass": float(sm.mean()),
                "mass_outside_modes": float((1 - sm).mean()),          # fix (crit §3)
                "valid_coverage": float(vc.mean()),
                "pose_entropy": float(ent.mean()),
                "normalized_entropy": float(normalized_entropy(w, K).mean()),  # H/log K (B.11)
                # KL(mu || uniform) = log K - H = log K * (1 - normalized_entropy)
                "concentration_vs_uniform": float((1 - normalized_entropy(w, K)).mean()),
                "recall_under_noise": float(rp_n["recall"].mean()),
            }
            all_rows.append(row)
            man.save_json(row, f"{shape}/{name}.json")

    # -- recall vs K + compute-vs-quality for the finite frame (fix #6, #9) ---
    import time as _time
    ksweep = {}
    for shape in shapes:
        x, R_gt, x0, G = symmetric_solid(shape, batch=batch, device=device, generator=gen)
        equiv = torch.einsum("bij,kjl->bkil", R_gt, G)
        S = G.shape[0]
        rows_k = []
        for K in sorted({1, max(1, S // 2), S, 2 * S}):
            m = FiniteFrame(g, x0, k=K, grid_size=grid, metric="chamfer")
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = _time.perf_counter()
            out = m(x)
            if device == "cuda":
                torch.cuda.synchronize()
            s, w = _samples_weights(out)
            rp = mode_recall_precision(s, w, equiv, g, tol=tol)
            rows_k.append({"K": K, "bound_min(1,K/|Stab|)": min(1.0, K / S),
                           "recall": float(rp["recall"].mean()),
                           "precision": float(rp["precision"].mean()),
                           "cost_sec": _time.perf_counter() - t0})
        ksweep[shape] = {"stabilizer_order": S, "sweep": rows_k}
    man.save_json(ksweep, "finite_frame_recall_vs_K.json")

    # -- report -------------------------------------------------------------
    header = ("| Shape | Method | Stab/reps | Recall | Precision | Sym mass | "
              "Mass outside | Concentr. | Recall(noise) |")
    sep = "|" + "---|" * 9
    lines = [header, sep]
    for r in all_rows:
        stab = r.get("stabilizer_order", r.get("discretized_reps"))
        mark = "~" if r.get("continuous_stabilizer") else ""
        lines.append(
            f"| {r['shape']} | {r['method']} | {mark}{stab} | "
            f"{r['mode_recall']:.3f} | {r['mode_precision']:.3f} | "
            f"{r['symmetry_mass']:.3f} | {r['mass_outside_modes']:.3f} | "
            f"{r['concentration_vs_uniform']:.3f} | {r['recall_under_noise']:.3f} |")
    table = "\n".join(lines)
    # recall-vs-K table for the cube (representative)
    kb = ksweep.get("cube", ksweep[list(ksweep)[0]])
    klines = [f"\nFinite-frame recall vs K (cube, |Stab|={kb['stabilizer_order']}):",
              "| K | bound | recall | precision | cost (s) |", "|---|---|---|---|---|"]
    for rk in kb["sweep"]:
        klines.append(f"| {rk['K']} | {rk['bound_min(1,K/|Stab|)']:.2f} | "
                      f"{rk['recall']:.3f} | {rk['precision']:.3f} | {rk['cost_sec']:.4f} |")
    table = table + "\n" + "\n".join(klines)
    body = (
        "Pose scored **modulo the object stabiliser**. `single-pose` recovers only "
        "~1/|Stab| of the equivalent poses (low recall); `finite-frame` and "
        "`boltzmann` recover the full stabiliser orbit (recall→1) at the cost of "
        "higher entropy.\n\n" + table + "\n\n"
        "Stabilisers: tetrahedron=12, cube=24, cone≈24 (discretised SO(2)), "
        "cylinder≈48 (discretised D∞). Grid size "
        f"{grid}, matching tolerance {tol} rad.")
    report.write_markdown(man.path("REPORT.md"), "Phase 4 - Pose Ambiguity",
                          [("Results", body)])
    man.save_json(all_rows, "summary.json")
    man.write()
    print(f"[phase4] wrote {man.dir}\n{table}")
    return man.dir
