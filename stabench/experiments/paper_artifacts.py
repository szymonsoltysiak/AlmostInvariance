"""Regenerate every paper-facing figure and table from stored results (§1, §7).

Nothing here re-runs a model.  It reads the saved per-run JSON and per-example
arrays and rebuilds the figures, LaTeX tables, CSV summaries and JSON metadata,
so a reviewer can regenerate all artifacts in seconds and so a plotting change
never requires recomputing an experiment.

That property is the point: every number in the paper traces to a saved raw
result plus a deterministic aggregation, with the run manifest (config, seed,
git commit, environment) sitting next to it.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

from .. import report
from ..stats import conditioned_bins

# experiment name -> (run-directory glob, results filename)
# Patterns must be class-explicit.  A bare "waymo-population-*" also matches
# "waymo-population-pedestrian-*", and since the newest match wins, the vehicle
# entry silently resolved to the pedestrian run -- reporting pedestrian numbers
# under the vehicle label.  Each class now has its own key and its own pattern.
SOURCES = {
    "waymo_population": ("waymo-population-vehicle-*", "waymo_population.json"),
    "waymo_population_pedestrian": ("waymo-population-pedestrian-*",
                                    "waymo_population.json"),
    "waymo_sensitivity": ("waymo-sensitivity-vehicle-*",
                          "waymo_sensitivity.json"),
    "waymo_sensitivity_pedestrian": ("waymo-sensitivity-pedestrian-*",
                                     "waymo_sensitivity.json"),
    "waymo_temporal": ("waymo-temporal-vehicle-*", "waymo_temporal.json"),
    "waymo_temporal_pedestrian": ("waymo-temporal-pedestrian-*",
                                  "waymo_temporal.json"),
    "waymo_class_comparison": ("waymo-class-comparison-*",
                               "waymo_class_comparison.json"),
    "waymo_retrieval": ("waymo-retrieval-*", "waymo_retrieval.json"),
    "waymo_intervention": ("waymo-intervention-*", "waymo_intervention.json"),
    "spice_population": ("spice-population-*", "spice_population.json"),
    "spice_energy_force": ("spice-energy-force-*", "spice_energy_force.json"),
    "pcam": ("pcam-*", "pcam.json"),
    "jetclass": ("jetclass-*", "jetclass.json"),
}


def latest_runs(out_root="runs") -> dict:
    """Most recent run directory for each experiment (timestamped names sort)."""
    found = {}
    for name, (pat, fname) in SOURCES.items():
        cands = sorted(glob.glob(os.path.join(out_root, pat)))
        cands = [c for c in cands if os.path.exists(os.path.join(c, fname))]
        if cands:
            found[name] = {"dir": cands[-1], "results": os.path.join(cands[-1], fname),
                           "n_runs_available": len(cands)}
    return found


def _load(path):
    with open(path) as f:
        return json.load(f)


def _manifest(run_dir):
    p = os.path.join(run_dir, "manifest.json")
    return _load(p) if os.path.exists(p) else {}


def build(out_root="runs", report_dir="reports/artifacts", verbose=True):
    """Rebuild all artifacts; returns a manifest of what was produced."""
    os.makedirs(report_dir, exist_ok=True)
    fig_dir = os.path.join(report_dir, "figures")
    tab_dir = os.path.join(report_dir, "tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)

    runs = latest_runs(out_root)
    produced = {"figures": [], "tables": [], "csv": [], "sources": {}}
    provenance = {}
    for name, info in runs.items():
        man = _manifest(info["dir"])
        provenance[name] = {
            "run_dir": info["dir"],
            "git_commit": man.get("git", {}).get("commit"),
            "git_dirty": man.get("git", {}).get("dirty"),
            "seed": man.get("seed"),
            "timestamp": man.get("timestamp"),
            "config": man.get("config", {}),
        }
    produced["sources"] = provenance

    # ---------------- Figure 1: near-singular mass -----------------------
    for key, score_key, label in (
            ("waymo_population", "s_yaw", "Waymo vehicles"),
            ("spice_population", "s_pca", "SPICE molecules")):
        if key not in runs:
            continue
        npz = glob.glob(os.path.join(runs[key]["dir"], "per_example", "*.npz"))
        if not npz:
            continue
        z = np.load(npz[0], allow_pickle=False)
        series = {}
        if score_key in z:
            series[label] = z[score_key]
        for extra in ("s_sign", "s_12", "s_23", "orientation"):
            if extra in z:
                series[f"{label}: {extra}"] = z[extra]
        if series:
            p = report.plot_cdf(
                series, os.path.join(fig_dir, f"fig1_{key}.png"),
                xlabel="degeneracy score $s$",
                title=f"Figure 1: near-singular mass, {label}",
                thresholds=(0.01, 0.02, 0.05))
            produced["figures"].append(os.path.basename(p))

    # ---------------- Table 1: Waymo ------------------------------------
    if "waymo_sensitivity" in runs:
        res = _load(runs["waymo_sensitivity"]["results"])
        rows = []
        for label, e in res.get("methods", {}).items():
            if label.startswith("_"):
                continue
            rkey = next((k for k in e if k.startswith("r=")), None)
            if rkey is None:
                continue
            m = e[rkey]
            rig = e.get("rigidity", {})
            pose = e.get("pose_sensitivity_deg_per_m", {})
            rows.append({
                "method": label, "family": e.get("family", ""),
                "sens_p50": m["median"], "sens_p95": m["p95"],
                "sens_p99": m["p99"],
                "rho_inv_s_sign": m["channels"]["s_sign"]["spearman_with_inv_s"]["spearman"],
                "sigma_min_p05": rig.get("sigma_min", {}).get("p05", float("nan")),
                "pose_sens_p99": pose.get("p99", float("nan")),
            })
        if rows:
            cols = [("Method", "method"), ("Family", "family"),
                    ("$S$ p50", "sens_p50"), ("$S$ p95", "sens_p95"),
                    ("$S$ p99", "sens_p99"),
                    (r"$\rho(S,1/s_{sign})$", "rho_inv_s_sign"),
                    (r"$\sigma_{min}$ p05", "sigma_min_p05"),
                    ("pose $S$ p99", "pose_sens_p99")]
            tex = report.latex_table(
                rows, cols,
                caption="Waymo v2.0.1 validation, vehicle crops. Sensitivity is "
                        "the unified Dirac-embedded object-space estimator at a "
                        "fixed input radius; empirical estimates, not certified "
                        "suprema.",
                label="tab:waymo")
            with open(os.path.join(tab_dir, "table1_waymo.tex"), "w") as f:
                f.write(tex)
            report.write_csv(rows, os.path.join(tab_dir, "table1_waymo.csv"))
            produced["tables"] += ["table1_waymo.tex"]
            produced["csv"] += ["table1_waymo.csv"]

    # ---------------- Table 2: molecular --------------------------------
    if "spice_energy_force" in runs:
        res = _load(runs["spice_energy_force"]["results"])
        rows = []
        for name, e in res.get("methods", {}).items():
            if "error" in e:
                continue
            fkey = next((k for k in e if k.startswith("force_sensitivity[")), None)
            fs = e.get(fkey, {}) if fkey else {}
            rows.append({
                "method": name,
                "energy_mae": e["energy"]["mae"],
                "force_mae": e["force"]["mae"],
                "force_mae_near": e["force"]["mae_near_sigma"],
                "force_mae_far": e["force"]["mae_far_sigma"],
                "energy_near_over_far": e["energy_vs_force_ratio"]["energy_near_over_far"],
                "force_near_over_far": e["energy_vs_force_ratio"]["force_near_over_far"],
                "sf_p95": fs.get("p95", float("nan")),
                "sf_p99": fs.get("p99", float("nan")),
                "group_evals": e.get("n_group_evals", 1),
                "train_seconds": e.get("train_seconds", float("nan")),
            })
        if rows:
            cols = [("Method", "method"), ("E MAE", "energy_mae"),
                    ("F MAE", "force_mae"), (r"F MAE near $\Sigma$", "force_mae_near"),
                    (r"F MAE far $\Sigma$", "force_mae_far"),
                    ("E near/far", "energy_near_over_far"),
                    ("F near/far", "force_near_over_far"),
                    ("$S_F$ p95", "sf_p95"), ("$S_F$ p99", "sf_p99"),
                    ("group evals", "group_evals")]
            tex = report.latex_table(
                rows, cols,
                caption="SPICE 2.0.1, molecule-level split. Energies kcal/mol, "
                        "forces kcal/mol/\\AA. Forces are obtained by autograd "
                        "through the canonicalizer.",
                label="tab:spice")
            with open(os.path.join(tab_dir, "table2_spice.tex"), "w") as f:
                f.write(tex)
            report.write_csv(rows, os.path.join(tab_dir, "table2_spice.csv"))
            produced["tables"] += ["table2_spice.tex"]
            produced["csv"] += ["table2_spice.csv"]

    # ---------------- Figure 2 / 4: conditioned sensitivity -------------
    if "waymo_sensitivity" in runs:
        res = _load(runs["waymo_sensitivity"]["results"])
        methods = res.get("methods", {})
        for cname in ("s_yaw", "s_sign"):
            panels = {}
            for label, e in methods.items():
                if label.startswith("_"):
                    continue
                rkey = next((k for k in e if k.startswith("r=")), None)
                if rkey and cname in e[rkey].get("channels", {}):
                    panels[label] = e[rkey]["channels"][cname]["bins_log"]
            if panels:
                p = report.plot_failure_modes(
                    panels, os.path.join(fig_dir, f"fig4_failure_modes_{cname}.png"),
                    title=f"Figure 4: sensitivity as {cname} $\\to 0$")
                if p:
                    produced["figures"].append(os.path.basename(p))
            hard = methods.get("yaw-hard-pca")
            if hard:
                rkey = next((k for k in hard if k.startswith("r=")), None)
                ch = hard[rkey]["channels"].get(cname) if rkey else None
                if ch:
                    p = report.plot_degeneracy_conditioned(
                        ch["bins_log"],
                        os.path.join(fig_dir, f"fig2_hard_pca_{cname}.png"),
                        ylabel="$\\hat S_\\epsilon$",
                        title=f"Figure 2: hard PCA sensitivity vs {cname}",
                        fit=ch.get("powerlaw"))
                    if p:
                        produced["figures"].append(os.path.basename(p))

    # ---------------- Figure 5: molecular energy vs force ---------------
    if "spice_energy_force" in runs:
        res = _load(runs["spice_energy_force"]["results"])
        for name, e in res.get("methods", {}).items():
            if "error" in e:
                continue
            panels = {"energy MAE": e["energy"]["bins_log_s_pca"],
                      "force MAE": e["force"]["bins_log_s_pca"]}
            fkey = next((k for k in e if k.startswith("force_sensitivity[")), None)
            if fkey:
                panels["force sensitivity"] = e[fkey]["bins_log_s_pca"]
            p = report.plot_failure_modes(
                panels,
                os.path.join(fig_dir, f"fig5_{name.replace('=','_')}.png"),
                title=f"Figure 5 ({name}): energy vs force vs $s_{{PCA}}$")
            if p:
                produced["figures"].append(os.path.basename(p))

    # ---------------- Figure 6: empirical Pareto panels ------------------
    # Axes are chosen to be ones the methods actually DIFFER on.  An earlier
    # version plotted median sigma_min, which is 1.0 for almost every method, so
    # the y-axis showed 1e-7 numerical noise and the methods without square
    # frames were silently dropped.  p05 of sigma_min discriminates (0 for a
    # collapsing frame, 1 for a rigid one), and the compute panel includes every
    # method because group evaluations are always defined.
    pts, flip = [], {}
    if "waymo_temporal" in runs:
        tres = _load(runs["waymo_temporal"]["results"])
        for k, v in tres.items():
            if isinstance(v, dict) and "jump_rates" in v:
                r90 = v["jump_rates"].get(">90.0deg", {}).get("rate")
                if r90 is not None:
                    flip[k] = r90
    if "waymo_sensitivity" in runs:
        res = _load(runs["waymo_sensitivity"]["results"])
        for label, e in res.get("methods", {}).items():
            if label.startswith("_"):
                continue
            rkey = next((k for k in e if k.startswith("r=")), None)
            if not rkey:
                continue
            rig = e.get("rigidity", {}).get("sigma_min", {})
            # match the temporal flip rate by method-name prefix
            fr = next((v for k, v in flip.items() if label.startswith(k[:12])),
                      float("nan"))
            pts.append({
                "family": e.get("family", "?"), "label": label,
                "sensitivity_p99": e[rkey]["p99"],
                "sensitivity_p95": e[rkey]["p95"],
                "rigidity_p05": rig.get("p05", float("nan")),
                "compute": max(e.get("n_group_evals", 1),
                               e.get("n_output_poses", 1), 1),
                "stability": -e[rkey]["p99"],
                "flip_rate": fr,
            })
    for x_key, y_key, xl, yl, fname in (
            ("sensitivity_p99", "compute",
             "sensitivity p99 (lower is better)",
             "group evaluations per forward (cost)",
             "fig6_pareto_sensitivity_vs_compute.png"),
            ("sensitivity_p99", "rigidity_p05",
             "sensitivity p99 (lower is better)",
             "frame rigidity $\\sigma_{min}$ p05 (higher is better)",
             "fig6_pareto_sensitivity_vs_rigidity.png"),
            ("compute", "stability",
             "group evaluations per forward (cost)",
             "stability ($-$sensitivity p99, higher is better)",
             "fig6_pareto_compute_vs_stability.png")):
        sub = [q for q in pts if np.isfinite(q.get(x_key, np.nan))
               and np.isfinite(q.get(y_key, np.nan))]
        if not sub:
            continue
        p = report.plot_pareto_families(
            sub, os.path.join(fig_dir, fname), x_key=x_key, y_key=y_key,
            x_label=xl, y_label=yl,
            title="Figure 6: empirical constrained frontier over evaluated "
                  "configurations")
        if p:
            produced["figures"].append(os.path.basename(p))
    if pts:
        report.write_csv(pts, os.path.join(tab_dir, "pareto_points.csv"))
        produced["csv"].append("pareto_points.csv")

    # ---------------- optional experiments -------------------------------
    for key, fname, title in (
            ("pcam", "pcam.json", "PCam: does the discontinuity propagate?"),
            ("jetclass", "jetclass.json", "JetClass: sensitivity as the tie closes")):
        if key not in runs:
            continue
        res = _load(runs[key]["results"])
        ms = {k: v for k, v in res.get("methods", {}).items()
              if isinstance(v, dict) and "error" not in v}
        panels = {}
        for k, v in ms.items():
            b = v.get("bins_rep_vs_c4gap") or v.get("bins_rep_vs_gap")
            if b:
                panels[k] = b
        if panels:
            p = report.plot_failure_modes(
                panels, os.path.join(fig_dir, f"{key}_rep_sensitivity.png"),
                title=title)
            if p:
                produced["figures"].append(os.path.basename(p))
        rows = []
        for k, v in ms.items():
            rows.append({
                "method": k,
                "accuracy": v.get("accuracy", float("nan")),
                "auroc": v.get("auroc", float("nan")),
                "consistency": v.get("c4_consistency",
                                     v.get("permutation_consistency", float("nan"))),
                "rep_sens_p95": v.get("representation_sensitivity", {}).get("p95", float("nan")),
                "pred_sens_p95": v.get("prediction_sensitivity", {}).get("p95", float("nan")),
                "rho_rep_vs_inv_gap": (
                    v.get("spearman(rep_sens, 1/c4_gap)")
                    or v.get("spearman(rep, 1/gap)") or {}).get("spearman", float("nan")),
                "group_evals": v.get("n_group_evals", 1),
            })
        if rows:
            cols = [("Method", "method"), ("Acc", "accuracy"), ("AUROC", "auroc"),
                    ("Consistency", "consistency"),
                    ("rep $S$ p95", "rep_sens_p95"),
                    ("pred $S$ p95", "pred_sens_p95"),
                    (r"$\rho$(rep,$1/s$)", "rho_rep_vs_inv_gap"),
                    ("evals", "group_evals")]
            with open(os.path.join(tab_dir, f"table_{key}.tex"), "w") as f:
                f.write(report.latex_table(
                    rows, cols,
                    caption=f"{key}: orientation/ordering canonicalization.",
                    label=f"tab:{key}"))
            report.write_csv(rows, os.path.join(tab_dir, f"table_{key}.csv"))
            produced["tables"].append(f"table_{key}.tex")
            produced["csv"].append(f"table_{key}.csv")

    # ---------------- cross-domain population geometry -------------------
    series = {}
    for key, npz_key, label in (
            ("waymo_population", "s_sign", "Waymo vehicles (sign stratum)"),
            ("waymo_population", "s_yaw", "Waymo vehicles (eigengap stratum)"),
            ("spice_population", "s_pca", "SPICE molecules ($s_{PCA}$)"),
            ("pcam", "c4_gap", "PCam patches (C4 gap)"),
            ("jetclass", "gap", "JetClass jets (tie gap)")):
        if key not in runs:
            continue
        for f in glob.glob(os.path.join(runs[key]["dir"], "per_example", "*.npz")):
            z = np.load(f, allow_pickle=False)
            if npz_key in z:
                series[label] = z[npz_key]
                break
    if len(series) > 1:
        p = report.plot_cdf(
            series, os.path.join(fig_dir, "fig1_all_domains_singular_mass.png"),
            xlabel="degeneracy score $s$ (domain-specific, all dimensionless)",
            title="Figure 1: near-singular mass across all four domains",
            thresholds=(0.001, 0.01, 0.05))
        if p:
            produced["figures"].append(os.path.basename(p))

    with open(os.path.join(report_dir, "artifact_manifest.json"), "w") as f:
        json.dump(produced, f, indent=2)
    if verbose:
        print(f"[artifacts] {len(produced['figures'])} figures, "
              f"{len(produced['tables'])} LaTeX tables, "
              f"{len(produced['csv'])} CSVs -> {report_dir}")
        for name, p in provenance.items():
            print(f"  {name}: {p['run_dir']} (commit "
                  f"{str(p['git_commit'])[:8]}, seed {p['seed']})")
        missing = set(SOURCES) - set(runs)
        if missing:
            print(f"  not yet run: {sorted(missing)}")
    return produced


def run(*, seed=0, device=None, out_root="runs", quick=False,
        final=False, allow_dirty=False,
        report_dir="reports/artifacts"):
    return build(out_root=out_root, report_dir=report_dir)
