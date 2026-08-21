"""Phase 1: controlled synthetic benchmark.

Compares the full method roster on each group over a degeneracy sweep.  Principal
outputs are the **degeneracy-conditioned curves** (metrics vs distance to Sigma)
and Pareto frontiers.  Multiple seeds give bootstrap confidence intervals on
every aggregate (improvement B.7); invariance/orbit are reported as *empirical
estimates* with estimator metadata (B.3).
"""
from __future__ import annotations

import os

import numpy as np
import torch

from .. import report
from ..eval import _agg, evaluate_method, per_example_table, strip_tensors
from ..reproducibility import RunManifest
from ..stats import bootstrap_ci
from .common import PARETO_COLUMNS, build_roster, build_swept_dataset

GRAD_SKIP = {"finite-frame", "boltzmann-frame", "Sn-hard-sort"}


def _eval_all(group_name, seed, device, n_per_level, levels, quick):
    gen = torch.Generator(device=device).manual_seed(seed)
    x, deg, degn, ref, group = build_swept_dataset(group_name, n_per_level, levels, device, gen)
    roster = build_roster(group, ref, quick=quick)
    results = []
    for method in roster:
        do_grad = method.name not in GRAD_SKIP
        res = evaluate_method(method, group, x, degeneracy_fn=deg,
                              degeneracy_fn_normalized=degn,
                              sensitivity_radius=1e-2,
                              do_jacobian=do_grad, do_adversarial=do_grad,
                              generator=gen)
        results.append(res)
    return results, group


def run(group_name="SO2", *, seed=0, device=None, out_root="runs",
        n_per_level=64, levels=None, quick=False, seeds=3):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    levels = levels or [1.0, 0.5, 0.25, 0.1, 0.05, 0.0]
    if quick:
        n_per_level, levels, seeds = 16, [1.0, 0.3, 0.05, 0.0], 2

    seed_list = [seed + i for i in range(seeds)]
    cfg = dict(experiment="phase1_synthetic", group=group_name, seeds=seed_list,
               device=device, n_per_level=n_per_level, levels=levels, quick=quick)
    man = RunManifest(f"phase1-{group_name}", cfg, seed, root=out_root)

    # --- evaluate across seeds -------------------------------------------
    per_seed = []          # list over seeds of (list of method results)
    for s in seed_list:
        res, group = _eval_all(group_name, s, device, n_per_level, levels, quick)
        per_seed.append(res)
    method_names = [r["method"] for r in per_seed[0]]

    # aggregate scalar metrics across seeds (mean + bootstrap CI, B.7)
    KEYS = [("invariance_defect", "mean"), ("orbit_defect", "mean"),
            ("unified_sensitivity", "p95"), ("unified_sensitivity", "p99"),
            ("random_sensitivity", "mean"), ("adversarial_sensitivity", "p95"),
            ("wasserstein_sensitivity", "mean"),
            ("identity_preservation", "preservation_ratio"),
            ("cost_sec_per_batch", None)]
    seed_agg = {name: {} for name in method_names}
    for mi, name in enumerate(method_names):
        for key, sub in KEYS:
            label = f"{key}.{sub}" if sub else key
            vals = []
            for s in range(len(seed_list)):
                node = per_seed[s][mi].get(key, {})
                v = node.get(sub) if (sub and isinstance(node, dict)) else node
                if isinstance(v, (int, float)) and np.isfinite(v):
                    vals.append(v)
            if vals:
                lo, mean, hi = bootstrap_ci(vals) if len(vals) > 1 else (vals[0], vals[0], vals[0])
                seed_agg[name][label] = {"mean": mean, "ci95": [lo, hi], "n_seeds": len(vals)}

    # --- figures from seed 0 --------------------------------------------
    base = per_seed[0]
    fig_dir = os.path.dirname(man.path("figures", ".keep"))
    report.plot_pareto(base, "invariance_defect.mean", "adversarial_sensitivity.p95",
                       os.path.join(fig_dir, "pareto_inv_vs_sensitivity.png"),
                       x_label="invariance defect (mean)",
                       y_label="adversarial sensitivity (p95)",
                       title=f"{group_name}: invariance vs stability")
    report.plot_pareto(base, "orbit_defect.mean", "invariance_defect.mean",
                       os.path.join(fig_dir, "pareto_orbit_vs_inv.png"),
                       x_label="orbit defect (mean)", y_label="invariance defect (mean)",
                       title=f"{group_name}: orbit fidelity vs invariance")

    # degeneracy-conditioned curves are the PRINCIPAL result (B.4): use the
    # NORMALIZED degeneracy score on the x-axis.
    for method_res in base:
        pe = per_example_table(method_res)
        man.save_json(pe, f"per_example/{method_res['method']}.json")
        man.save_json(strip_tensors(method_res), f"aggregate/{method_res['method']}.json")
        score_key = "degeneracy_score_normalized" if "degeneracy_score_normalized" in pe else "degeneracy_score"
        for metric in ("adversarial_sensitivity", "random_sensitivity",
                       "orbit_defect", "invariance_defect", "wasserstein_sensitivity"):
            if score_key in pe and metric in pe:
                report.plot_conditioned(
                    pe, score_key, metric,
                    os.path.join(fig_dir, f"conditioned_{method_res['method']}_{metric}.png"),
                    title=f"{method_res['method']}: {metric} vs normalized distance to Sigma")

    # --- report table with CIs ------------------------------------------
    def fmt(name, key):
        c = seed_agg[name].get(key)
        if not c:
            return "-"
        return f"{c['mean']:.3g} ±{(c['ci95'][1]-c['ci95'][0])/2:.2g}"
    # Unified sensitivity (p95/p99) is the PRINCIPAL comparable column (rec #1);
    # random/adv/Wasserstein are secondary diagnostics.
    cols = [("Inv defect", "invariance_defect.mean"), ("Orbit", "orbit_defect.mean"),
            ("Unified sens p95", "unified_sensitivity.p95"),
            ("Unified sens p99", "unified_sensitivity.p99"),
            ("Adv p95", "adversarial_sensitivity.p95"),
            ("Wass sens", "wasserstein_sensitivity.mean"),
            ("Identity", "identity_preservation.preservation_ratio"),
            ("Cost s", "cost_sec_per_batch")]
    lines = ["| Method | " + " | ".join(h for h, _ in cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for name in method_names:
        lines.append("| " + name + " | " + " | ".join(fmt(name, k) for _, k in cols) + " |")
    table = "\n".join(lines)

    man.save_json({"seed_aggregates": seed_agg, "seeds": seed_list}, "summary.json")
    est = base[1]["invariance_defect"].get("estimator", "?")

    # per-sample vs mean-blur orbit defect for the frame distributions (crit #3):
    # the "Orbit" column above is the mean-blur; the per-sample defect is ~0.
    dist_lines = []
    for r in base:
        do = r.get("distributional_orbit")
        if do:
            dist_lines.append(
                f"| {r['method']} | {do['expected_sample_orbit_defect']['mean']:.3g} "
                f"| {do['mean_blur_orbit_defect']['mean']:.3g} |")
    dist_tbl = ""
    if dist_lines:
        dist_tbl = ("\n\n**Probability/finite frames — orbit defect split (crit #3):**\n\n"
                    "| Method | per-sample orbit (≈0 ⇒ faithful) | mean-blur orbit |\n"
                    "|---|---|---|\n" + "\n".join(dist_lines) +
                    "\n\nThe `Orbit` column in the main table is the *mean-blur* "
                    "(distance of the averaged canonical object to the orbit); the "
                    "per-sample defect above shows the individual poses are valid.")

    body = (f"Group **{group_name}** | {len(seed_list)} seeds | {len(levels)} degeneracy "
            f"levels x {n_per_level} examples. Inv/Orb are empirical estimates "
            f"(estimator: `{est}`). Values are mean ± half-CI95 across seeds.\n\n"
            f"{table}{dist_tbl}\n\n"
            "Principal figures: `figures/conditioned_*` (metrics vs *normalized* "
            "distance to Sigma) and `figures/pareto_*`. Wasserstein sensitivity is "
            "the distributional sensitivity for the probability/finite frames "
            "(replaces the old `nan`).")
    report.write_markdown(man.path("REPORT.md"), f"Phase 1 - {group_name}", [("Results", body)])
    man.write()
    print(f"[phase1:{group_name}] wrote {man.dir}")
    print(table)
    return man.dir
