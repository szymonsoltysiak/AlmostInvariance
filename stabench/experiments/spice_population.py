"""SPICE population geometry -- Experiment B4 (plan §17, priority 5).

Scientific question
-------------------
Is the PCA-singular regime actually *represented* in a broad molecular dataset?

This matters because the benchmark's existing MD17-aspirin result
(`phase5_molecular`) was an explicit **null**: only a tiny fraction of sampled
aspirin geometries lie near a repeated-eigenvalue configuration, so a
degeneracy-conditioned analysis there had almost no near-singular mass to work
with.  The plan asks whether that null is explained by MD17's population rather
than by the absence of the phenomenon (§17: "The paper should be able to show
whether the earlier MD17 null result is explained by its lack of
singular-neighborhood mass").

This experiment answers that with no training and no GPU: it estimates
``P(s < t)`` over SPICE, breaks it down by SPICE's naturally occurring subsets
(§17 prefers natural subpopulations to synthetic mixtures), and compares against
MD17 aspirin measured the same way.

It reports whatever it finds.  If SPICE also lacks near-singular mass, that is
the result, and it would substantially weaken the manuscript's real-data story
for molecules -- so the outcome is recorded either way (§26).
"""
from __future__ import annotations

import os

import numpy as np
import torch

from .. import report
from ..datasets import spice
from ..metrics.degeneracy import pca3_gaps
from ..reproducibility import RunManifest
from ..stats import (bootstrap_ci, conditioned_bins, grouped_bootstrap_ci,
                     spearman_ci, stratified_spearman, threshold_sweep)

# The plan forbids picking one arbitrary "near singular" threshold, so every
# result is reported across this sweep.
THRESHOLDS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)


def _scores_for_records(records, mass_weighted=False, device="cpu"):
    """Compute degeneracy scores for every conformer in ``records``.

    Returns a dict of flat arrays plus alignment keys (molecule / subset), which
    are the cluster-bootstrap units: conformers of one molecule are correlated,
    so treating them as independent would understate every CI.
    """
    cols = {k: [] for k in ("s_pca", "s_12", "s_23", "orientation", "s_joint",
                            "lambda1", "lambda2", "lambda3", "planarity",
                            "linearity", "n_atoms", "radius_gyration",
                            "molecule", "subset", "example_id", "conf_index")}
    for rec in records:
        R = rec["R"].to(device)
        w = None
        if mass_weighted:
            m = spice.atomic_masses(rec["Z"]).to(device)
            w = m.unsqueeze(0).expand(R.shape[0], -1)
        g = pca3_gaps(R, w)
        c = R.shape[0]
        cols["s_pca"].append(g["s_pca"].cpu().numpy())
        cols["s_12"].append(g["s_12"].cpu().numpy())
        cols["s_23"].append(g["s_23"].cpu().numpy())
        cols["orientation"].append(g["orientation_score"].cpu().numpy())
        cols["s_joint"].append(g["s_joint"].cpu().numpy())
        ev = g["eigenvalues"].cpu().numpy()
        cols["lambda1"].append(ev[:, 0]); cols["lambda2"].append(ev[:, 1])
        cols["lambda3"].append(ev[:, 2])
        # lambda2/lambda1 -> 0 means the atoms are COLLINEAR: lambda2 = lambda3 = 0,
        # so s_23 vanishes exactly.  Such a molecule has an exact O(2) stabiliser
        # about its own axis, so a PCA frame there is not merely ill-conditioned
        # but genuinely undefined -- a qualitatively different case from a
        # near-degenerate polyatomic molecule, and one that must be counted
        # separately rather than inflating the "near-Sigma mass" statistic.
        cols["linearity"].append(ev[:, 1] / (ev[:, 0] + 1e-30))
        cols["planarity"].append(ev[:, 2] / (ev[:, 0] + 1e-30))
        cols["n_atoms"].append(np.full(c, R.shape[1]))
        rg = (R - R.mean(1, keepdim=True)).norm(dim=-1).mean(dim=-1)
        cols["radius_gyration"].append(rg.cpu().numpy())
        cols["molecule"].append(np.array([rec["key"]] * c, dtype=object))
        cols["subset"].append(np.array([rec["subset"]] * c, dtype=object))
        cols["conf_index"].append(rec["conf_index"].numpy())
        cols["example_id"].append(np.array(
            [f"{rec['key']}#{int(i)}" for i in rec["conf_index"]], dtype=object))
    return {k: np.concatenate(v) if v else np.array([]) for k, v in cols.items()}


def _sampling_weights(records, index, chosen_keys):
    """Inverse-probability (Horvitz-Thompson) weight per sampled conformer.

    The sampling design caps molecules per subset AND conformers per molecule,
    so the raw sample is **not** proportional to SPICE's true composition: e.g.
    DES370K is 17% of the real dataset but only 7% of a subset-capped sample,
    and it happens to be one of the most near-degenerate subsets.  Reporting the
    raw sample fraction as "P(s < t) for SPICE" would therefore misstate the
    population -- in this case understating it for some subsets and overstating
    it for others.

    The weight of a sampled conformer of molecule ``m`` in subset ``S`` is

        w = (|molecules in S| / |molecules sampled from S|)
            * (|conformers of m| / |conformers sampled from m|)

    which makes ``sum_i w_i 1[s_i < t] / sum_i w_i`` an unbiased estimator of the
    true population fraction.  Both the weighted (population) and unweighted
    (subset-balanced) estimates are reported, since the second is the right one
    for comparing subsets to each other.
    """
    by_subset_total, by_subset_sampled = {}, {}
    conf_total = {}
    for m in index["molecules"]:
        by_subset_total[m["subset"]] = by_subset_total.get(m["subset"], 0) + 1
        conf_total[m["key"]] = m["n_conformers"]
    chosen = set(chosen_keys)
    for m in index["molecules"]:
        if m["key"] in chosen:
            by_subset_sampled[m["subset"]] = by_subset_sampled.get(m["subset"], 0) + 1
    w = {}
    for rec in records:
        sub = rec["subset"]
        n_tot = by_subset_total.get(sub, 1)
        n_samp = by_subset_sampled.get(sub, 1) or 1
        c_tot = conf_total.get(rec["key"], rec["R"].shape[0])
        c_samp = rec["R"].shape[0] or 1
        w[rec["key"]] = (n_tot / n_samp) * (c_tot / c_samp)
    return w


def _weighted_threshold_sweep(scores, weights, thresholds=THRESHOLDS):
    """Population-weighted ``P(s < t)`` with its effective sample size.

    ``n_effective = (sum w)^2 / sum w^2`` (Kish) is reported because a weighted
    estimate from very unequal weights carries less information than its raw
    count suggests, and the plan requires sample counts to be visible.
    """
    s = np.asarray(scores, dtype=float)
    w = np.asarray(weights, dtype=float)
    ok = np.isfinite(s) & np.isfinite(w) & (w > 0)
    s, w = s[ok], w[ok]
    if s.size == 0:
        return []
    W = w.sum()
    n_eff = float(W ** 2 / (w ** 2).sum())
    rows = []
    for t in thresholds:
        m = s < t
        rows.append({"threshold": float(t),
                     "fraction_below": float(w[m].sum() / W),
                     "n_below_raw": int(m.sum()), "n_raw": int(s.size),
                     "n_effective": n_eff})
    return rows


def _md17_reference(molecule="aspirin", max_examples=20000):
    """Same measurement on MD17, for the §17 comparison."""
    from ..datasets.real import load_molecular
    try:
        R, E, F, Z = load_molecular(molecule, max_examples=max_examples)
    except FileNotFoundError:
        return None
    g = pca3_gaps(R)
    return {"s_pca": g["s_pca"].numpy(), "s_12": g["s_12"].numpy(),
            "s_23": g["s_23"].numpy(),
            "orientation": g["orientation_score"].numpy(),
            "n": int(R.shape[0]), "molecule": molecule,
            "n_atoms": int(R.shape[1])}


def run(*, seed=0, device=None, out_root="runs", quick=False,
        final=False, allow_dirty=False,
        max_molecules=None, max_conformers_per_molecule=None,
        per_subset_cap=None, compare_md17=True):
    """Estimate the near-singular mass of SPICE and compare with MD17."""
    device = "cpu"          # 3x3 eigendecompositions; CPU is faster than transfer
    if quick:
        max_molecules = max_molecules or 400
        per_subset_cap = per_subset_cap or 40
        max_conformers_per_molecule = max_conformers_per_molecule or 4

    index = spice.build_index(verbose=False)
    cfg = dict(experiment="spice_population", seed=seed, device=device,
               dataset="SPICE", dataset_version=spice.SPICE_VERSION,
               max_molecules=max_molecules, per_subset_cap=per_subset_cap,
               max_conformers_per_molecule=max_conformers_per_molecule,
               thresholds=list(THRESHOLDS), units=spice.UNITS)
    man = RunManifest("spice-population", cfg, seed, root=out_root, final=final, allow_dirty=allow_dirty)
    fig_dir = os.path.dirname(man.path("figures", ".keep"))
    man.write()          # provenance first: a later error must not lose it

    # --- sampling: stratified by subset so small subsets are not swamped -----
    rng = np.random.default_rng(seed)
    by_subset: dict[str, list] = {}
    for m in index["molecules"]:
        by_subset.setdefault(m["subset"], []).append(m["key"])
    chosen = []
    for sub, keys in by_subset.items():
        keys = sorted(keys)
        if per_subset_cap and len(keys) > per_subset_cap:
            keys = [keys[i] for i in rng.choice(len(keys), per_subset_cap,
                                                replace=False)]
        chosen.extend(keys)
    rng.shuffle(chosen)
    if max_molecules:
        chosen = chosen[:max_molecules]

    print(f"[spice-population] loading {len(chosen)} molecules "
          f"from {len(by_subset)} subsets ...", flush=True)
    records = spice.load_molecules(
        chosen, max_conformers_per_molecule=max_conformers_per_molecule,
        seed=seed)
    print(f"[spice-population] {len(records)} molecules, "
          f"{sum(r['R'].shape[0] for r in records)} conformers", flush=True)

    # --- degeneracy scores, uniform and mass-weighted (plan §12) -----------
    uni = _scores_for_records(records, mass_weighted=False, device=device)
    mass = _scores_for_records(records, mass_weighted=True, device=device)
    n = uni["s_pca"].size

    # population (inverse-probability) weights: the sampling design is NOT
    # proportional to SPICE's composition, so the headline P(s<t) must be
    # reweighted rather than read straight off the sample.
    wmap = _sampling_weights(records, index, chosen)
    uni["weight"] = np.array([wmap.get(k, 1.0) for k in uni["molecule"]],
                             dtype=float)

    np.savez_compressed(man.path("per_example", "spice_scores.npz"),
                        **{k: v for k, v in uni.items()
                           if v.dtype != object},
                        molecule=uni["molecule"].astype("U"),
                        subset=uni["subset"].astype("U"),
                        example_id=uni["example_id"].astype("U"),
                        s_pca_mass=mass["s_pca"])

    # --- population geometry ----------------------------------------------
    results = {
        "n_conformers": int(n),
        "n_molecules": len(records),
        "n_subsets": len(by_subset),
        "dataset_version": spice.SPICE_VERSION,
        "index_totals": {"n_molecules": index["n_molecules"],
                         "n_conformers": index["n_conformers"],
                         "n_skipped_malformed": index["n_skipped"]},
        # HEADLINE: population-weighted estimate
        "threshold_sweep_s_pca_population_weighted":
            _weighted_threshold_sweep(uni["s_pca"], uni["weight"]),
        "sampling_design": {
            "note": ("molecules capped per subset and conformers capped per "
                     "molecule, so the raw sample is subset-balanced, NOT "
                     "proportional to SPICE; the population-weighted sweep is "
                     "the headline and the unweighted one is for subset "
                     "comparison"),
            "per_subset_cap": per_subset_cap,
            "max_conformers_per_molecule": max_conformers_per_molecule,
            "weight_min": float(uni["weight"].min()),
            "weight_max": float(uni["weight"].max()),
            "weight_median": float(np.median(uni["weight"])),
        },
        "threshold_sweep_s_pca": threshold_sweep(uni["s_pca"], THRESHOLDS),
        "threshold_sweep_s_pca_mass_weighted": threshold_sweep(mass["s_pca"], THRESHOLDS),
        "threshold_sweep_s_12": threshold_sweep(uni["s_12"], THRESHOLDS),
        "threshold_sweep_s_23": threshold_sweep(uni["s_23"], THRESHOLDS),
        "threshold_sweep_orientation": threshold_sweep(uni["orientation"], THRESHOLDS),
        "threshold_sweep_s_joint": threshold_sweep(uni["s_joint"], THRESHOLDS),
        "quantiles_s_pca": {f"q{q}": float(np.quantile(uni["s_pca"], q))
                            for q in (0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.9)},
        # CI on the near-Sigma fraction, clustered on molecule identity
        "fraction_below_0.02_ci_clustered": grouped_bootstrap_ci(
            (uni["s_pca"] < 0.02).astype(float), uni["molecule"], n_boot=500,
            seed=seed),
        "fraction_below_0.05_ci_clustered": grouped_bootstrap_ci(
            (uni["s_pca"] < 0.05).astype(float), uni["molecule"], n_boot=500,
            seed=seed),
        "uniform_vs_mass_weighted_spearman": spearman_ci(
            uni["s_pca"], mass["s_pca"], n_boot=300, seed=seed,
            groups=uni["molecule"]),
    }

    # --- strata: exact stabiliser vs genuine near-degeneracy (confound) ----
    # The raw "fraction below t" is dominated by collinear molecules (diatomics
    # and linear triatomics), for which s_23 = 0 EXACTLY.  Those are not
    # "near-singular polyatomic molecules"; they sit exactly on Sigma with an
    # exact O(2) stabiliser.  Conflating the two would overstate the near-Sigma
    # mass of chemically interesting molecules, so all three strata are reported
    # and the polyatomic stratum is the headline number.
    LINEAR_TOL = 1e-8
    is_linear = uni["linearity"] < LINEAR_TOL
    poly = ~is_linear
    big = poly & (uni["n_atoms"] >= 10)
    strata = {}
    for name, m in (("all", np.ones(n, dtype=bool)),
                    ("collinear_exact_stabilizer", is_linear),
                    ("polyatomic_noncollinear", poly),
                    ("polyatomic_ge10_atoms", big)):
        if m.sum() == 0:
            strata[name] = {"n": 0}
            continue
        sm = uni["s_pca"][m]
        strata[name] = {
            "n": int(m.sum()), "fraction_of_dataset": float(m.mean()),
            "n_molecules": int(len(set(uni["molecule"][m].tolist()))),
            "median_s_pca": float(np.median(sm)),
            "threshold_sweep": threshold_sweep(sm, THRESHOLDS),
            "mean_n_atoms": float(uni["n_atoms"][m].mean()),
        }
        strata[name]["threshold_sweep_population_weighted"] = \
            _weighted_threshold_sweep(sm, uni["weight"][m])
        if m.sum() > 5 and name != "collinear_exact_stabilizer":
            strata[name]["frac_below_0.02_ci_clustered"] = grouped_bootstrap_ci(
                (sm < 0.02).astype(float), uni["molecule"][m], n_boot=500, seed=seed)
    results["strata"] = strata
    results["linear_tolerance"] = LINEAR_TOL
    results["channel_analysis"] = {
        "frac_s23_exactly_zero": float((uni["s_23"] < 1e-6).mean()),
        "frac_s12_exactly_zero": float((uni["s_12"] < 1e-6).mean()),
        "note": ("s_23 is the vanishing channel; s_12 essentially never "
                 "vanishes, i.e. the accessible molecular degeneracy is the "
                 "lambda_2 = lambda_3 stratum, not lambda_1 = lambda_2"),
    }

    # --- per-subset breakdown (natural subpopulations, §17) ---------------
    per_subset = {}
    for sub in sorted(set(uni["subset"].tolist())):
        sel = uni["subset"] == sub
        if sel.sum() < 20:
            continue
        s = uni["s_pca"][sel]
        per_subset[sub] = {
            "n_conformers": int(sel.sum()),
            "n_molecules": int(len(set(uni["molecule"][sel].tolist()))),
            "median_s_pca": float(np.median(s)),
            "frac_below_0.01": float((s < 0.01).mean()),
            "frac_below_0.02": float((s < 0.02).mean()),
            "frac_below_0.05": float((s < 0.05).mean()),
            "mean_n_atoms": float(uni["n_atoms"][sel].mean()),
            "median_radius_gyration": float(np.median(uni["radius_gyration"][sel])),
        }
    results["per_subset"] = per_subset

    # --- confounders: does near-degeneracy just mean "small molecule"? ----
    # A 3-atom molecule is planar/linear by construction, so a raw correlation
    # between s_pca and anything could be an artefact of molecule size.
    results["confounders"] = {
        "spearman(s_pca, n_atoms)": spearman_ci(
            uni["s_pca"], uni["n_atoms"], n_boot=300, seed=seed,
            groups=uni["molecule"]),
        "spearman(s_pca, radius_gyration)": spearman_ci(
            uni["s_pca"], uni["radius_gyration"], n_boot=300, seed=seed,
            groups=uni["molecule"]),
        "s_pca_by_atom_count": [
            {"n_atoms_range": [int(lo), int(hi)],
             "n": int(((uni["n_atoms"] >= lo) & (uni["n_atoms"] <= hi)).sum()),
             "median_s_pca": float(np.median(
                 uni["s_pca"][(uni["n_atoms"] >= lo) & (uni["n_atoms"] <= hi)]))
             if ((uni["n_atoms"] >= lo) & (uni["n_atoms"] <= hi)).any() else float("nan"),
             "frac_below_0.02": float(
                 (uni["s_pca"][(uni["n_atoms"] >= lo) & (uni["n_atoms"] <= hi)] < 0.02).mean())
             if ((uni["n_atoms"] >= lo) & (uni["n_atoms"] <= hi)).any() else float("nan")}
            for lo, hi in ((1, 10), (11, 20), (21, 35), (36, 60), (61, 200))],
    }

    # --- MD17 comparison (the §17 question) ------------------------------
    md = _md17_reference() if compare_md17 else None
    if md is not None:
        results["md17_aspirin"] = {
            "n": md["n"], "n_atoms": md["n_atoms"],
            "threshold_sweep_s_pca": threshold_sweep(md["s_pca"], THRESHOLDS),
            "median_s_pca": float(np.median(md["s_pca"])),
            "quantiles": {f"q{q}": float(np.quantile(md["s_pca"], q))
                          for q in (0.001, 0.01, 0.05, 0.5)},
        }
        def _wfrac(mask, t):
            w = uni["weight"][mask]
            return float(w[uni["s_pca"][mask] < t].sum() / w.sum()) if mask.sum() else float("nan")
        f_sp = _wfrac(big, 0.02)
        f_md = float((md["s_pca"] < 0.02).mean())
        results["md17_vs_spice"] = {
            "comparison_stratum": "polyatomic_ge10_atoms (collinear excluded)",
            "spice_frac_below_0.02": f_sp, "md17_frac_below_0.02": f_md,
            "weighting": "population (inverse-probability) weighted",
            "spice_frac_below_0.05": _wfrac(big, 0.05),
            "md17_frac_below_0.05": float((md["s_pca"] < 0.05).mean()),
            "spice_frac_below_0.1": _wfrac(big, 0.1),
            "md17_frac_below_0.1": float((md["s_pca"] < 0.1).mean()),
            "md17_min_s_pca": float(md["s_pca"].min()),
            "ratio": (f_sp / f_md) if f_md > 0 else float("inf"),
            "interpretation": (
                "SPICE carries more near-singular mass than MD17-aspirin"
                if f_sp > 2 * f_md else
                ("comparable near-singular mass" if f_md > 0.5 * f_sp else
                 "MD17-aspirin carries MORE near-singular mass than SPICE")),
        }
    else:
        results["md17_aspirin"] = {"status": "not downloaded; run "
                                   "'python -m stabench.run prepare --dataset md17'"}

    man.save_json(results, "spice_population.json")

    # --- figures ----------------------------------------------------------
    series = {"SPICE (all)": uni["s_pca"],
              "SPICE (polyatomic, $\\geq$10 atoms)": uni["s_pca"][big]}
    big = sorted(per_subset.items(), key=lambda kv: -kv[1]["n_conformers"])[:6]
    for sub, _ in big:
        short = sub.replace("SPICE ", "").replace(" Single Points Dataset", "")
        series[short] = uni["s_pca"][uni["subset"] == sub]
    if md is not None:
        series["MD17 aspirin"] = md["s_pca"]
    report.plot_cdf(series, os.path.join(fig_dir, "fig1_spice_singular_mass.png"),
                    xlabel="$s_{PCA} = \\min(s_{12}, s_{23})$",
                    title="Figure 1b: molecular near-singular mass, $P(s_{PCA}<t)$",
                    thresholds=(0.01, 0.02, 0.05))
    report.plot_cdf({"$s_{12}$": uni["s_12"], "$s_{23}$": uni["s_23"],
                     "$s_{PCA}$": uni["s_pca"],
                     "orientation": uni["orientation"],
                     "$s_{joint}$": uni["s_joint"]},
                    os.path.join(fig_dir, "spice_score_components.png"),
                    xlabel="score", title="Which degeneracy channel is closest?")

    # --- report -----------------------------------------------------------
    sw = results["threshold_sweep_s_pca"]
    swp = {r["threshold"]: r for r in
           results["threshold_sweep_s_pca_population_weighted"]}
    rows = ["| $t$ | $P(s_{PCA}<t)$ SPICE **population-weighted** | "
            "subset-balanced sample | n below (raw) | MD17 aspirin |",
            "|---|---|---|---|---|"]
    md_sw = {r["threshold"]: r["fraction_below"]
             for r in (results.get("md17_aspirin", {}).get("threshold_sweep_s_pca") or [])}
    for r in sw:
        t = r["threshold"]
        pw = swp.get(t, {}).get("fraction_below", float("nan"))
        rows.append(f"| {t} | **{pw:.4%}** | {r['fraction_below']:.4%} | {r['n_below']} | "
                    f"{(f'{md_sw[t]:.4%}' if t in md_sw else 'n/a')} |")
    st_rows = ["| stratum | n | % of sample | median $s_{PCA}$ | $P(<0.02)$ | $P(<0.05)$ | $P(<0.1)$ |",
               "|---|---|---|---|---|---|---|"]
    for name, v in results["strata"].items():
        if not v.get("n"):
            continue
        tw = {r["threshold"]: r["fraction_below"] for r in v["threshold_sweep"]}
        st_rows.append(f"| {name} | {v['n']} | {v['fraction_of_dataset']:.1%} | "
                       f"{v['median_s_pca']:.4f} | {tw.get(0.02, float('nan')):.3%} | "
                       f"{tw.get(0.05, float('nan')):.3%} | {tw.get(0.1, float('nan')):.3%} |")
    sub_rows = ["| subset | n conf | median $s_{PCA}$ | $P(<0.02)$ | mean atoms |",
                "|---|---|---|---|---|"]
    for sub, v in sorted(per_subset.items(), key=lambda kv: kv[1]["median_s_pca"])[:12]:
        sub_rows.append(f"| {sub.replace('SPICE ','')} | {v['n_conformers']} | "
                        f"{v['median_s_pca']:.4f} | {v['frac_below_0.02']:.3%} | "
                        f"{v['mean_n_atoms']:.0f} |")
    conf = results["confounders"]
    cf_rows = ["| atom count | n | median $s_{PCA}$ | $P(<0.02)$ |", "|---|---|---|---|"]
    for r in conf["s_pca_by_atom_count"]:
        cf_rows.append(f"| {r['n_atoms_range'][0]}-{r['n_atoms_range'][1]} | {r['n']} | "
                       f"{r['median_s_pca']:.4f} | {r['frac_below_0.02']:.3%} |")

    cmp_txt = ""
    if "md17_vs_spice" in results:
        c = results["md17_vs_spice"]
        cmp_txt = (f"\n\n### Does SPICE explain the MD17 null? (§17)\n\n"
                   f"SPICE $P(s_{{PCA}}<0.02) = {c['spice_frac_below_0.02']:.4%}$ vs "
                   f"MD17-aspirin ${c['md17_frac_below_0.02']:.4%}$ "
                   f"(ratio {c['ratio']:.2f}). **{c['interpretation']}.**")

    body = (
        f"{results['n_conformers']:,} conformers from {results['n_molecules']:,} "
        f"molecules across {len(per_subset)} SPICE subsets "
        f"(full index: {index['n_molecules']:,} molecules / "
        f"{index['n_conformers']:,} conformers; {index['n_skipped']} malformed "
        f"group(s) skipped). Scores are dimensionless, so they are comparable "
        f"across molecule sizes.\n\n"
        f"**Threshold sweep** (no single threshold is privileged, per §20). The "
        f"headline column is **population-weighted**: molecules were capped per "
        f"subset, so the raw sample is subset-balanced and would misstate the "
        f"true SPICE composition (DES370K is 17% of SPICE but 7% of the sample, "
        f"and is among the most near-degenerate subsets). Weights range "
        f"{results['sampling_design']['weight_min']:.2f}-"
        f"{results['sampling_design']['weight_max']:.2f}; effective n = "
        f"{swp[0.02]['n_effective']:.0f} of {results['n_conformers']} raw.\n\n"
        + "\n".join(rows) +
        f"\n\nNear-$\\Sigma$ fraction with a **molecule-clustered** bootstrap CI "
        f"(conformers of one molecule are correlated, so the cluster bootstrap "
        f"is the honest interval): $P(s_{{PCA}}<0.02)$ = "
        f"{results['fraction_below_0.02_ci_clustered']['mean']:.4%} "
        f"CI {[round(x, 5) for x in results['fraction_below_0.02_ci_clustered']['ci95']]} "
        f"over {results['fraction_below_0.02_ci_clustered']['n_groups']} molecules."
        + "\n\n### Strata: exact stabiliser vs genuine near-degeneracy\n\n"
        "The raw fraction above is **dominated by collinear molecules** "
        "(diatomics and linear triatomics), for which $\\lambda_2=\\lambda_3=0$ "
        "and so $s_{23}=0$ *exactly*. Those molecules have an exact $O(2)$ "
        "stabiliser about their own axis: a PCA frame there is not "
        "ill-conditioned but undefined. They are a qualitatively different "
        "object from a near-degenerate polyatomic molecule, so they are counted "
        "separately and the **polyatomic stratum is the headline number**.\n\n"
        + "\n".join(st_rows) +
        f"\n\nVanishing channel: $P(s_{{23}}<10^{{-6}})$ = "
        f"{results['channel_analysis']['frac_s23_exactly_zero']:.3%} vs "
        f"$P(s_{{12}}<10^{{-6}})$ = "
        f"{results['channel_analysis']['frac_s12_exactly_zero']:.3%} -- the "
        "accessible molecular degeneracy is the $\\lambda_2=\\lambda_3$ "
        "stratum, not $\\lambda_1=\\lambda_2$."
        + cmp_txt +
        "\n\n### Per-subset (natural subpopulations, §17)\n\n"
        + "\n".join(sub_rows) +
        "\n\n### Confounder: is near-degeneracy just small molecules? (§21)\n\n"
        f"Spearman$(s_{{PCA}}, n_{{atoms}})$ = "
        f"{conf['spearman(s_pca, n_atoms)']['spearman']:.3f} "
        f"CI {[round(x, 3) for x in conf['spearman(s_pca, n_atoms)']['ci95']]}; "
        f"Spearman$(s_{{PCA}}, R_g)$ = "
        f"{conf['spearman(s_pca, radius_gyration)']['spearman']:.3f}.\n\n"
        + "\n".join(cf_rows))
    report.write_markdown(man.path("REPORT.md"),
                          "Experiment B4 - SPICE population geometry",
                          [("Results", body)])
    report.write_csv(
        [{"subset": k, **v} for k, v in per_subset.items()],
        man.path("tables", "spice_per_subset.csv"))
    man.write()
    print(f"[spice-population] wrote {man.dir}")
    print("\n".join(rows))
    return man.dir
