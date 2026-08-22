"""Vehicle versus pedestrian population geometry -- plan §6, §7, §8.

Scientific purpose
------------------
Vehicles are elongated, so their horizontal covariance keeps a large eigengap
and they almost never approach the PCA/axis-exchange singularity.  Pedestrians
are much closer to vertical cylinders, so they should populate that stratum far
more often.  Under the same sensor, the same preprocessing, the same
canonicalizer and the same evaluation protocol, object class is nearly the only
thing that differs -- which makes this a strong natural control.

The confounder that must be excluded first
------------------------------------------
Pedestrians carry fewer LiDAR points than vehicles and are seen at different
ranges, and a sparser cloud is noisier, so the class difference could be a
sparsity artefact.  Three controls are applied (§7):

1. **stratified** -- the comparison recomputed within joint strata of point
   count and range;
2. **matched subsampling** -- a nearest-neighbour matched cohort in
   (log point count, range), so the two classes are compared at like-for-like
   sampling density;
3. **residualisation** -- rank-space partial association with point count and
   range removed.

No object-class geometry claim is made until these agree.

The interaction question (§8) is fitted as a linear model with an explicit
class interaction term, but the binned curves remain the primary evidence: the
parametric model is a summary, not the result.
"""
from __future__ import annotations

import os

import numpy as np

from .. import report
from ..reproducibility import RunManifest
from ..stats import (conditioned_bins, grouped_bootstrap_ci, spearman_ci,
                     stratified_spearman, threshold_sweep)
from .waymo_population import load_scores

THRESHOLDS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
CACHE = os.path.join(os.environ.get("STABENCH_DATA", "data"), "cache")


def _cache(cat):
    return os.path.join(CACHE, f"waymo-2.0.1-validation-{cat}")


def _matched_cohort(a, b, seed=0, tol=0.35):
    """Nearest-neighbour matched subsample in (log point count, range).

    For each pedestrian observation the closest vehicle observation in
    standardised (log n_points, range) space is taken without replacement, and
    pairs further apart than ``tol`` standard deviations are dropped.  This
    compares the two classes at like-for-like sampling density rather than
    trusting a regression to remove the difference.
    """
    fa = np.stack([np.log1p(a["n_points"]), a["range_m"]], axis=1)
    fb = np.stack([np.log1p(b["n_points"]), b["range_m"]], axis=1)
    mu = np.concatenate([fa, fb]).mean(0)
    sd = np.concatenate([fa, fb]).std(0) + 1e-9
    fa, fb = (fa - mu) / sd, (fb - mu) / sd
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(fb))          # match the smaller class
    used = np.zeros(len(fa), dtype=bool)
    ia, ib = [], []
    # coarse grid bucketing keeps this near-linear instead of O(n^2)
    key = {}
    for i, v in enumerate(fa):
        key.setdefault((round(v[0], 1), round(v[1], 1)), []).append(i)
    for j in order:
        v = fb[j]
        best, bestd = -1, np.inf
        for dx in (0, -1, 1):
            for dy in (0, -1, 1):
                cell = (round(v[0], 1) + dx * 0.1, round(v[1], 1) + dy * 0.1)
                for i in key.get((round(cell[0], 1), round(cell[1], 1)), []):
                    if used[i]:
                        continue
                    d = float(np.hypot(*(fa[i] - v)))
                    if d < bestd:
                        best, bestd = i, d
            if best >= 0 and bestd < 0.05:
                break
        if best >= 0 and bestd <= tol:
            used[best] = True
            ia.append(best)
            ib.append(j)
    return np.asarray(ia, dtype=int), np.asarray(ib, dtype=int)


def _interaction_model(d_a, d_b, score="s_yaw", target=None):
    """Least-squares fit of ``y ~ log(1/s) + class + log(1/s):class + covariates``.

    Reported as a summary with the caveat that the binned curves are the primary
    evidence; a linear model on a strongly non-linear relationship is a
    convenience, not a result.
    """
    def design(d, cls):
        s = np.clip(d[score], 1e-9, None)
        x = np.log(1.0 / s)
        return np.column_stack([
            x, np.full_like(x, cls), x * cls,
            np.log1p(d["n_points"]), d["range_m"], np.ones_like(x)])
    if target is None:
        target = lambda d: np.log(np.clip(d["lambda1"] / (d["lambda2"] + 1e-12),
                                          1e-9, None))
    X = np.vstack([design(d_a, 0.0), design(d_b, 1.0)])
    y = np.concatenate([target(d_a), target(d_b)])
    ok = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    X, y = X[ok], y[ok]
    if X.shape[0] < 50:
        return {"note": "too few rows to fit"}
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    names = ["log_inv_s", "class", "log_inv_s_x_class", "log_points", "range",
             "intercept"]
    return {"coefficients": {n: float(b) for n, b in zip(names, beta)},
            "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
            "n": int(X.shape[0]),
            "note": ("interaction term log_inv_s_x_class is the quantity of "
                     "interest; binned curves remain the primary evidence, since "
                     "a linear model on a strongly non-linear relationship is a "
                     "summary rather than the result")}


def run(*, seed=0, device=None, out_root="runs", quick=False,
        final=False, allow_dirty=False, n_points=256, min_points=5,
        max_observations=None):
    cfg = dict(experiment="waymo_class_comparison", seed=seed,
               dataset="waymo", dataset_version="2.0.1", split="validation",
               classes=["VEHICLE", "PEDESTRIAN"], n_points_resampled=n_points,
               min_points=min_points, thresholds=list(THRESHOLDS),
               design=("identical pipeline for both classes; class is nearly the "
                       "only thing that differs, which is what makes this a "
                       "control rather than two separate experiments"))
    man = RunManifest("waymo-class-comparison", cfg, seed, root=out_root,
                      final=final, allow_dirty=allow_dirty)
    fig_dir = os.path.dirname(man.path("figures", ".keep"))
    man.write()

    cap = 20000 if quick else max_observations
    D = {}
    for cat in ("vehicle", "pedestrian"):
        d, info = load_scores(_cache(cat), n_points=n_points,
                              min_points=min_points, max_observations=cap,
                              seed=seed, device="cpu", verbose=False)
        D[cat] = d
        print(f"[class-comparison] {cat}: {d['s_yaw'].size:,} observations, "
              f"{len(set(d['track_id'].tolist())):,} tracks, "
              f"{info['n_logs_scored']} logs, median points "
              f"{np.median(d['n_points']):.0f}, median range "
              f"{np.median(d['range_m']):.1f} m", flush=True)
    V, P = D["vehicle"], D["pedestrian"]

    results = {"data": {c: {"n_observations": int(D[c]["s_yaw"].size),
                            "n_tracks": int(len(set(D[c]["track_id"].tolist()))),
                            "median_points": float(np.median(D[c]["n_points"])),
                            "median_range_m": float(np.median(D[c]["range_m"])),
                            "median_s_yaw": float(np.median(D[c]["s_yaw"])),
                            "median_s_sign": float(np.median(D[c]["s_sign"]))}
                        for c in D}}

    # ---------------- §6 head-to-head population table -------------------
    head = []
    for t in THRESHOLDS:
        row = {"threshold": t}
        for c, d in (("vehicle", V), ("pedestrian", P)):
            for ch in ("s_yaw", "s_sign", "s_joint"):
                row[f"{c}_{ch}"] = float((d[ch] < t).mean())
            ev = (d["s_yaw"] < t).astype(float)
            ci = grouped_bootstrap_ci(ev, d["track_id"], n_boot=400, seed=seed)
            row[f"{c}_s_yaw_ci"] = ci["ci95"]
            row[f"{c}_n_tracks"] = ci["n_groups"]
        row["eigengap_ratio_ped_over_veh"] = (
            row["pedestrian_s_yaw"] / row["vehicle_s_yaw"]
            if row["vehicle_s_yaw"] > 0 else float("inf"))
        head.append(row)
    results["population_head_to_head"] = head

    for c, d in (("vehicle", V), ("pedestrian", P)):
        tr = {}
        for tid, s in zip(d["track_id"], d["s_yaw"]):
            tr[tid] = min(tr.get(tid, np.inf), float(s))
        tmin = np.array(list(tr.values()))
        results[f"{c}_quantiles"] = {
            "s_yaw": {f"q{q}": float(np.quantile(d["s_yaw"], q))
                      for q in (0.1, 0.25, 0.5, 0.75)},
            "s_sign": {f"q{q}": float(np.quantile(d["s_sign"], q))
                       for q in (0.1, 0.25, 0.5, 0.75)},
            "track_min_s_yaw": {
                "n_tracks": int(tmin.size),
                "median": float(np.median(tmin)),
                "threshold_sweep": threshold_sweep(tmin, THRESHOLDS)},
        }

    # ---------------- §7 confounder controls -----------------------------
    ctrl = {}
    # (a) stratified: within joint strata of point count and range
    strata = []
    pq = np.quantile(np.concatenate([V["n_points"], P["n_points"]]),
                     [0.25, 0.5, 0.75])
    rq = np.quantile(np.concatenate([V["range_m"], P["range_m"]]),
                     [0.33, 0.66])
    for i, (plo, phi) in enumerate(zip([0] + list(pq), list(pq) + [np.inf])):
        for j, (rlo, rhi) in enumerate(zip([0] + list(rq), list(rq) + [np.inf])):
            row = {"points_range": [float(plo), float(phi)],
                   "sensor_range": [float(rlo), float(rhi)]}
            for c, d in (("vehicle", V), ("pedestrian", P)):
                m = ((d["n_points"] >= plo) & (d["n_points"] < phi)
                     & (d["range_m"] >= rlo) & (d["range_m"] < rhi))
                row[f"{c}_n"] = int(m.sum())
                row[f"{c}_median_s_yaw"] = (float(np.median(d["s_yaw"][m]))
                                            if m.sum() else float("nan"))
                row[f"{c}_frac_below_0.05"] = (float((d["s_yaw"][m] < 0.05).mean())
                                               if m.sum() else float("nan"))
            if min(row["vehicle_n"], row["pedestrian_n"]) >= 30:
                strata.append(row)
    ctrl["stratified_by_points_and_range"] = strata
    good = [s for s in strata
            if np.isfinite(s["vehicle_frac_below_0.05"])
            and np.isfinite(s["pedestrian_frac_below_0.05"])]
    ctrl["stratified_verdict"] = {
        "n_strata": len(good),
        "n_strata_pedestrian_closer": int(sum(
            s["pedestrian_frac_below_0.05"] > s["vehicle_frac_below_0.05"]
            for s in good)),
        "median_ratio_across_strata": float(np.median([
            s["pedestrian_frac_below_0.05"] / s["vehicle_frac_below_0.05"]
            for s in good if s["vehicle_frac_below_0.05"] > 0])) if good else float("nan"),
    }

    # (b) matched subsampling
    ia, ib = _matched_cohort(V, P, seed=seed)
    if ia.size >= 50:
        mv = {k: v[ia] for k, v in V.items()}
        mp = {k: v[ib] for k, v in P.items()}
        ctrl["matched"] = {
            "n_pairs": int(ia.size),
            "vehicle_median_points": float(np.median(mv["n_points"])),
            "pedestrian_median_points": float(np.median(mp["n_points"])),
            "vehicle_median_range": float(np.median(mv["range_m"])),
            "pedestrian_median_range": float(np.median(mp["range_m"])),
            "vehicle_median_s_yaw": float(np.median(mv["s_yaw"])),
            "pedestrian_median_s_yaw": float(np.median(mp["s_yaw"])),
            "threshold_sweep": {
                c: threshold_sweep(d["s_yaw"], THRESHOLDS)
                for c, d in (("vehicle", mv), ("pedestrian", mp))},
            "ratio_below_0.05": (
                float((mp["s_yaw"] < 0.05).mean() / (mv["s_yaw"] < 0.05).mean())
                if (mv["s_yaw"] < 0.05).mean() > 0 else float("inf")),
        }
    else:
        ctrl["matched"] = {"note": f"only {ia.size} matched pairs found"}

    # (c) residualisation: rank-space partial association
    allc = np.concatenate([np.zeros(V["s_yaw"].size), np.ones(P["s_yaw"].size)])
    alls = np.concatenate([V["s_yaw"], P["s_yaw"]])
    alln = np.concatenate([V["n_points"], P["n_points"]])
    allr = np.concatenate([V["range_m"], P["range_m"]])
    allt = np.concatenate([V["track_id"], P["track_id"]])
    from ..stats import partial_spearman
    ctrl["residualised"] = {
        "spearman(class, s_yaw)": spearman_ci(allc, alls, n_boot=300, seed=seed,
                                              groups=allt),
        "partial_spearman(class, s_yaw | points, range)": partial_spearman(
            allc, alls, [alln, allr]),
        "note": ("a negative association means the pedestrian class has SMALLER "
                 "s_yaw, i.e. sits closer to the axis-exchange stratum"),
    }
    results["confounder_controls"] = ctrl

    # ---------------- §8 interaction model -------------------------------
    results["interaction_model"] = _interaction_model(V, P)

    man.save_json(results, "waymo_class_comparison.json")
    np.savez_compressed(
        man.path("per_example", "class_scores.npz"),
        vehicle_s_yaw=V["s_yaw"], vehicle_s_sign=V["s_sign"],
        vehicle_n_points=V["n_points"], vehicle_range=V["range_m"],
        pedestrian_s_yaw=P["s_yaw"], pedestrian_s_sign=P["s_sign"],
        pedestrian_n_points=P["n_points"], pedestrian_range=P["range_m"])

    # ---------------- figures --------------------------------------------
    report.plot_cdf(
        {"vehicles: $s_{yaw}$": V["s_yaw"],
         "pedestrians: $s_{yaw}$": P["s_yaw"],
         "vehicles: sign": V["s_sign"],
         "pedestrians: sign": P["s_sign"]},
        os.path.join(fig_dir, "figA_class_population_ecdf.png"),
        xlabel="degeneracy score", thresholds=(0.02, 0.05, 0.1),
        title="Vehicles vs pedestrians: which singular stratum is populated")
    if "n_pairs" in ctrl.get("matched", {}):
        report.plot_cdf(
            {"vehicles (matched)": V["s_yaw"][ia],
             "pedestrians (matched)": P["s_yaw"][ib]},
            os.path.join(fig_dir, "figA_class_population_matched.png"),
            xlabel="$s_{yaw}$", thresholds=(0.02, 0.05, 0.1),
            title="Matched on point count and range")

    # ---------------- report ---------------------------------------------
    rows = ["| $t$ | veh eigengap | ped eigengap | ratio | veh sign | ped sign |",
            "|---|---|---|---|---|---|"]
    for r in head:
        rows.append(f"| {r['threshold']} | {100*r['vehicle_s_yaw']:.4f}% | "
                    f"{100*r['pedestrian_s_yaw']:.4f}% | "
                    f"{r['eigengap_ratio_ped_over_veh']:.1f}x | "
                    f"{100*r['vehicle_s_sign']:.3f}% | "
                    f"{100*r['pedestrian_s_sign']:.3f}% |")
    sv = ctrl["stratified_verdict"]
    mt = ctrl.get("matched", {})
    res = ctrl["residualised"]
    body = (
        f"Both classes processed by the **identical** pipeline -- same split, "
        f"same version, same crop construction, same scores -- so object class "
        f"is nearly the only thing that differs.\n\n"
        f"| class | observations | tracks | median points | median range |\n"
        f"|---|---|---|---|---|\n" +
        "".join(f"| {c} | {v['n_observations']:,} | {v['n_tracks']:,} | "
                f"{v['median_points']:.0f} | {v['median_range_m']:.1f} m |\n"
                for c, v in results["data"].items()) +
        "\n### Population geometry\n\n" + "\n".join(rows) +
        "\n\n### Confounder controls (§7)\n\n"
        "Pedestrians carry fewer points, so the class difference has to be shown "
        "to survive controls before any geometry claim is made.\n\n"
        f"**Stratified** by joint point-count and range strata: pedestrians are "
        f"closer to the stratum in "
        f"{sv['n_strata_pedestrian_closer']} of {sv['n_strata']} strata, median "
        f"ratio {sv['median_ratio_across_strata']:.2f}x.\n\n"
        + (f"**Matched** cohort of {mt['n_pairs']:,} pairs "
           f"(vehicle median {mt['vehicle_median_points']:.0f} points / "
           f"{mt['vehicle_median_range']:.1f} m vs pedestrian "
           f"{mt['pedestrian_median_points']:.0f} / "
           f"{mt['pedestrian_median_range']:.1f} m): median $s_{{yaw}}$ "
           f"{mt['vehicle_median_s_yaw']:.4f} vs "
           f"{mt['pedestrian_median_s_yaw']:.4f}, ratio below 0.05 "
           f"{mt['ratio_below_0.05']:.2f}x.\n\n"
           if "n_pairs" in mt else f"**Matched**: {mt.get('note','')}\n\n")
        + f"**Residualised**: Spearman(class, $s_{{yaw}}$) = "
        f"{res['spearman(class, s_yaw)']['spearman']:+.3f}; after removing point "
        f"count and range in rank space, "
        f"{res['partial_spearman(class, s_yaw | points, range)'].get('partial_spearman', float('nan')):+.3f}. "
        f"Negative means pedestrians sit closer to the axis-exchange stratum.\n\n"
        "### Interaction model (§8)\n\n"
        f"```json\n{results['interaction_model'].get('coefficients')}\n```\n"
        f"$R^2$ = {results['interaction_model'].get('r2', float('nan')):.3f}, "
        f"n = {results['interaction_model'].get('n', 0)}. "
        f"{results['interaction_model'].get('note','')}")
    report.write_markdown(man.path("REPORT.md"),
                          "Vehicles vs pedestrians: active singular strata",
                          [("Results", body)])
    man.write()
    print(f"[class-comparison] wrote {man.dir}")
    print("\n".join(rows))
    return man.dir
