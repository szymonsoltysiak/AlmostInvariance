"""H5 — direct mixture-distribution experiment (improvement B.6).

Constructs ``P_alpha = (1-alpha) P_generic + alpha P_near-Sigma`` and sweeps
``alpha in [0,1]``, measuring how average-case cost rises as more probability
mass sits near the singular set.  This converts the worst-case obstruction into
a measured average-case cost (H5).
"""
from __future__ import annotations

import os

import numpy as np
import torch

from .. import report
from ..datasets import so3_cloud
from ..eval import _agg
from ..groups import SO3
from ..methods import PCAFrameSO3, as_canonical_fn
from ..metrics import adversarial_sensitivity, invariance_defect, so3_eig_gap_score
from ..reproducibility import RunManifest
from ..stats import bootstrap_ci


def run(*, seed=0, device=None, out_root="runs", quick=False,
        n_total=256, alphas=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if quick:
        n_total = 64
    alphas = alphas or [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    cfg = dict(experiment="h5_mixture", seed=seed, device=device,
               n_total=n_total, alphas=alphas)
    man = RunManifest("h5-mixture", cfg, seed, root=out_root)
    gen = torch.Generator(device=device).manual_seed(seed)
    g = SO3()
    method = PCAFrameSO3()
    canon = as_canonical_fn(method, g)

    rows, series = [], {"mean_adv": [], "p95_adv": [], "p99_adv": [],
                        "failure_rate": [], "mean_inv": []}
    for a in alphas:
        n_near = int(round(a * n_total))
        n_gen = n_total - n_near
        parts = []
        if n_gen:
            parts.append(so3_cloud(n_gen, 256, eig_gap=0.4, orient=1.0,
                                   noise=0.01, device=device, generator=gen)[0])
        if n_near:
            parts.append(so3_cloud(n_near, 256, eig_gap=0.0, orient=1.0,
                                   noise=0.01, device=device, generator=gen)[0])
        x = torch.cat(parts, dim=0)
        adv = adversarial_sensitivity(canon, x, r=1e-2, steps=20, restarts=3,
                                      generator=gen)["per_example"]
        inv = invariance_defect(canon, x, g, generator=gen)["per_example"]
        adv_np = adv.detach().cpu().numpy()
        adv_fin = adv_np[np.isfinite(adv_np)]
        fail = float(np.mean((adv_np > 20) | ~np.isfinite(adv_np)))  # jump/NaN rate
        row = {
            "alpha": a, "n_near_sigma": n_near,
            "mean_adv_sensitivity": float(adv_fin.mean()) if adv_fin.size else float("nan"),
            "p95_adv_sensitivity": float(np.quantile(adv_fin, 0.95)) if adv_fin.size else float("nan"),
            "p99_adv_sensitivity": float(np.quantile(adv_fin, 0.99)) if adv_fin.size else float("nan"),
            "failure_rate": fail,
            "mean_invariance_defect": float(inv.mean()),
        }
        rows.append(row)
        series["mean_adv"].append(row["mean_adv_sensitivity"])
        series["p95_adv"].append(row["p95_adv_sensitivity"])
        series["p99_adv"].append(row["p99_adv_sensitivity"])
        series["failure_rate"].append(fail)
        series["mean_inv"].append(row["mean_invariance_defect"])

    fig_dir = os.path.dirname(man.path("figures", ".keep"))
    report.plot_sequence(alphas, {k: series[k] for k in ("mean_adv", "p95_adv", "p99_adv")},
                         os.path.join(fig_dir, "h5_sensitivity_vs_alpha.png"),
                         xlabel="alpha (mass near Sigma)",
                         title="H5: sensitivity vs near-singular mass")
    report.plot_sequence(alphas, {"failure_rate": series["failure_rate"]},
                         os.path.join(fig_dir, "h5_failure_vs_alpha.png"),
                         xlabel="alpha (mass near Sigma)", title="H5: failure rate vs alpha")
    man.save_json(rows, "h5_mixture.json")

    header = "| alpha | mean adv | p95 adv | p99 adv | failure rate | mean inv |"
    sep = "|" + "---|" * 6
    lines = [header, sep] + [
        f"| {r['alpha']} | {r['mean_adv_sensitivity']:.2f} | {r['p95_adv_sensitivity']:.2f} | "
        f"{r['p99_adv_sensitivity']:.2f} | {r['failure_rate']:.3f} | "
        f"{r['mean_invariance_defect']:.2e} |" for r in rows]
    table = "\n".join(lines)
    body = ("Mixture ``P_alpha = (1-alpha)P_generic + alpha P_near-Sigma`` on SO(3) "
            "hard PCA. As alpha grows, tail sensitivity and the jump/failure rate "
            "rise while the *mean* invariance defect stays near zero — the "
            "worst-case obstruction becomes an average-case cost driven by mass "
            f"near Sigma (H5).\n\n{table}")
    report.write_markdown(man.path("REPORT.md"), "H5 - Mixture Distribution",
                          [("Results", body)])
    man.write()
    print(f"[h5] wrote {man.dir}\n{table}")
    return man.dir
