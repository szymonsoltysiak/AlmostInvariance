"""Phase 3: real scanned objects (ModelNet40 point clouds under SO(3)).

Evaluates the canonicalization roster on real clouds under random rotations.
Where absolute pose is unavailable we prioritise invariance, identity
preservation, stability, frame rigidity, compute and, per improvement B.14,
**category-stratified** results plus the correlation of each object's sensitivity
with its estimated distance to the singular set (eigengap).

Requires ModelNet40:  ``python -m stabench.run prepare --dataset modelnet40``.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from .. import report
from ..datasets.real import load_modelnet40
from ..eval import evaluate_method, per_example_table, strip_tensors
from ..groups import SO3
from ..methods import NoCanon, PCAFrameSO3, SO3RelaxedFrame, BoltzmannFrame, FiniteFrame
from ..metrics import so3_eig_gap_score, so3_eig_gap_normalized
from ..reproducibility import RunManifest
from ..stats import bootstrap_ci

# ModelNet40 class names (index order of the standard HDF5 release).
MODELNET40_CLASSES = [
    "airplane", "bathtub", "bed", "bench", "bookshelf", "bottle", "bowl", "car",
    "chair", "cone", "cup", "curtain", "desk", "door", "dresser", "flower_pot",
    "glass_box", "guitar", "keyboard", "lamp", "laptop", "mantel", "monitor",
    "night_stand", "person", "piano", "plant", "radio", "range_hood", "sink",
    "sofa", "stairs", "stool", "table", "tent", "toilet", "tv_stand", "vase",
    "wardrobe", "xbox"]


def _corr(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan"), float("nan")
    a, b = a[ok], b[ok]
    pear = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    spear = float(np.corrcoef(ra, rb)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    return pear, spear


def run(*, seed=0, device=None, out_root="runs", max_examples=512, quick=False):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if quick:
        max_examples = 128
    cfg = dict(experiment="phase3_pointclouds", seed=seed, device=device,
               max_examples=max_examples)
    man = RunManifest("phase3-modelnet40", cfg, seed, root=out_root)
    gen = torch.Generator(device=device).manual_seed(seed)

    pts, labels = load_modelnet40("test", max_examples=max_examples)
    idx = torch.randperm(pts.shape[1], generator=torch.Generator().manual_seed(seed))[:512]
    x = pts[:, idx, :].to(device)
    x = x - x.mean(dim=1, keepdim=True)
    labels = labels.numpy()

    group = SO3()
    ref = x[0]

    # --- data characterisation (B.14) -----------------------------------
    eig = so3_eig_gap_score(x).cpu().numpy()
    eign = so3_eig_gap_normalized(x).cpu().numpy()
    near_frac = float(np.mean(eign < 0.05))
    data_stats = {
        "n_objects": int(x.shape[0]), "n_points": int(x.shape[1]),
        "normalization": "centered per-object",
        "eigengap_mean": float(eig.mean()), "eigengap_median": float(np.median(eig)),
        "eigengap_p10": float(np.quantile(eig, 0.1)),
        "normalized_eigengap_mean": float(eign.mean()),
        # fraction below several thresholds (rec #10), not only 0.05
        "fraction_near_sigma": {f"<{t}": float(np.mean(eign < t))
                                for t in (0.02, 0.05, 0.1, 0.2)},
        "n_categories": int(len(np.unique(labels))),
    }

    roster = [NoCanon(), PCAFrameSO3(), SO3RelaxedFrame(0.05),
              BoltzmannFrame(group, ref, eps=0.05, grid_size=64 if not quick else 32),
              FiniteFrame(group, ref, k=3, grid_size=64 if not quick else 32)]
    GRAD_SKIP = {"finite-frame", "boltzmann-frame"}

    results, correlations = [], {}
    for method in roster:
        do_grad = method.name not in GRAD_SKIP
        res = evaluate_method(method, group, x, degeneracy_fn=so3_eig_gap_score,
                              degeneracy_fn_normalized=so3_eig_gap_normalized,
                              sensitivity_radius=1e-2,
                              do_jacobian=do_grad, do_adversarial=do_grad, generator=gen)
        man.save_json(strip_tensors(res), f"aggregate/{method.name}.json")
        results.append(res)
        # B.14: correlate per-object sensitivity with distance to Sigma
        pe = per_example_table(res)
        sens_key = "adversarial_sensitivity" if "adversarial_sensitivity" in pe else "random_sensitivity"
        if "degeneracy_score" in pe and sens_key in pe:
            inv_gap = 1.0 / (np.asarray(pe["degeneracy_score"]) + 1e-6)
            pear, spear = _corr(inv_gap, pe[sens_key])
            correlations[method.name] = {
                "sensitivity_metric": sens_key,
                "pearson(sens, 1/eigengap)": pear,
                "spearman(sens, 1/eigengap)": spear}

    # --- category-stratified table (top categories by count) ------------
    counts = {int(c): int((labels == c).sum()) for c in np.unique(labels)}
    top_cats = sorted(counts, key=counts.get, reverse=True)[:6]
    pca_pe = per_example_table(results[1])            # hard-pca per-example
    strat = {}
    if "random_sensitivity" in pca_pe:
        rs = np.asarray(pca_pe["random_sensitivity"])
        for c in top_cats:
            m = labels[: len(rs)] == c
            name = MODELNET40_CLASSES[c] if c < len(MODELNET40_CLASSES) else str(c)
            lo, mean, hi = bootstrap_ci(rs[m]) if m.sum() > 1 else (float("nan"),) * 3
            strat[name] = {"n": int(m.sum()), "pca_rand_sens_mean": mean,
                           "ci95": [lo, hi]}

    man.save_json({"data": data_stats, "correlations": correlations,
                   "category_stratified": strat}, "stratified.json")

    cols = [("Inv defect", "invariance_defect.mean"),
            ("Orbit defect", "orbit_defect.mean"),
            ("Rand sens", "random_sensitivity.mean"),
            ("Wass sens", "wasserstein_sensitivity.mean"),
            ("Identity", "identity_preservation.preservation_ratio"),
            ("Cost (s)", "cost_sec_per_batch")]
    table = report.markdown_table(results, cols)

    corr_lines = ["| Method | sens metric | Pearson(sens,1/gap) | Spearman |",
                  "|---|---|---|---|"]
    for k, v in correlations.items():
        corr_lines.append(f"| {k} | {v['sensitivity_metric']} | "
                          f"{v['pearson(sens, 1/eigengap)']:.3f} | "
                          f"{v['spearman(sens, 1/eigengap)']:.3f} |")
    strat_lines = ["| Category | n | PCA rand-sens mean |", "|---|---|---|"]
    for name, v in strat.items():
        strat_lines.append(f"| {name} | {v['n']} | {v['pca_rand_sens_mean']:.3g} |")

    body = (f"{max_examples} ModelNet40 clouds under SO(3), {data_stats['n_categories']} "
            f"categories. Fraction near Σ (normalized eigengap < 0.05): "
            f"**{near_frac:.2%}**.\n\n{table}\n\n"
            "### Sensitivity correlated with distance to Σ (B.14)\n"
            "Positive correlation means objects closer to a repeated-eigenvalue "
            "configuration are more sensitive.\n\n" + "\n".join(corr_lines) +
            "\n\n### Category-stratified (hard PCA random sensitivity)\n\n" +
            "\n".join(strat_lines))
    report.write_markdown(man.path("REPORT.md"), "Phase 3 - ModelNet40", [("Results", body)])
    man.write()
    print(f"[phase3] wrote {man.dir}\n{table}")
    return man.dir
