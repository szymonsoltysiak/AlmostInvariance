"""Waymo population geometry -- Experiment A1 (plan §5, priority 1).

Scientific question
-------------------
How often does *naturally occurring* real data approach the yaw-canonicalization
singularity?

The plan is explicit that this is "a central result, not merely dataset
description" (§5).  The topological argument says a faithful deterministic
canonicalizer must lose uniform stability near the singular set; whether that
matters in practice is a question about the **data distribution**, and this
experiment measures it directly, before any model is trained.

What is measured
----------------
``s_yaw = (lambda_1 - lambda_2)/(lambda_1 + lambda_2)`` on the horizontal
covariance of each object crop -- zero exactly on the horizontally isotropic
stratum, where the leading horizontal axis and hence the hard yaw canonicalizer
is undefined.  Also the sign-rule degeneracy statistic (§4.3), because a hard
yaw canonicalizer can tear by axis exchange *or* by 180-degree sign flip, and
the joint score is the distance to whichever failure is nearer.

``P(s_yaw < t)`` is reported across a threshold sweep and stratified by sensor
range, point count, visibility, object size and track age (§5), with
track-clustered bootstrap CIs -- frames of one track are strongly correlated, so
treating them as independent would badly overstate precision.

Reported honestly either way: if real LiDAR data almost never approaches the
singular stratum, that is the finding, and it would mean the instability is
real but rare -- which is itself a substantive claim about the manuscript's
scope (§26).
"""
from __future__ import annotations

import os

import numpy as np
import torch

from .. import report
from ..datasets.lidar_objects import SequentialLidarObjects, batch_observations
from ..metrics.degeneracy import (yaw_eigengap_normalized, yaw_eigenvalues,
                                  yaw_joint_degeneracy,
                                  yaw_sign_moment_normalized)
from ..reproducibility import RunManifest
from ..stats import (conditioned_bins, grouped_bootstrap_ci, spearman_ci,
                     stratified_spearman, threshold_sweep)

THRESHOLDS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
DEFAULT_CACHE = os.path.join(os.environ.get("STABENCH_DATA", "data"), "cache",
                             "waymo-2.0.1-validation-vehicle")


def load_scores(cache_dir=DEFAULT_CACHE, n_points=256, min_points=1,
                max_observations=None, seed=0, device="cpu", batch=4096,
                verbose=True):
    """Compute degeneracy scores + covariates for every cached observation.

    Crops are resampled to a fixed ``n_points`` only to form batches; the true
    point count is kept as a covariate because the plan requires controlling for
    it (§21), and because sparsity is the single most plausible confounder for
    any degeneracy effect (sparse objects are both more isotropic and noisier).
    """
    store = SequentialLidarObjects(cache_dir, "waymo", "2.0.1", "validation")
    logs = store.logs()
    if not logs:
        raise FileNotFoundError(
            f"no cached Waymo observations in {cache_dir}. Build with:\n"
            f"  python -m stabench.run waymo-cache --segments 60")
    scored_logs = 0
    cols = {k: [] for k in ("s_yaw", "s_sign", "s_joint", "lambda1", "lambda2",
                            "n_points", "range_m", "length", "width", "height",
                            "num_lidar_points_in_box", "track_length",
                            "time_index", "timestamp", "yaw_gt",
                            "track_id", "log_id", "example_id")}
    total = 0
    for li, log in enumerate(logs):
        pts, meta = store.load_log(log)
        keep = [i for i, m in enumerate(meta) if m["n_points"] >= min_points]
        for s in range(0, len(keep), batch):
            idx = keep[s:s + batch]
            x = batch_observations([pts[i] for i in idx], n_points,
                                   device=device, seed=seed)
            ev = yaw_eigenvalues(x)
            cols["s_yaw"].append(yaw_eigengap_normalized(x).cpu().numpy())
            cols["s_sign"].append(yaw_sign_moment_normalized(x).cpu().numpy())
            cols["s_joint"].append(yaw_joint_degeneracy(x).cpu().numpy())
            cols["lambda1"].append(ev[:, 0].cpu().numpy())
            cols["lambda2"].append(ev[:, 1].cpu().numpy())
            for i in idx:
                m = meta[i]
                cols["n_points"].append(m["n_points"])
                cols["range_m"].append(m["range_m"])
                cols["length"].append(m["box_dims"][0])
                cols["width"].append(m["box_dims"][1])
                cols["height"].append(m["box_dims"][2])
                cols["num_lidar_points_in_box"].append(m["num_lidar_points_in_box"])
                cols["track_length"].append(m["track_length"])
                cols["time_index"].append(m["time_index"])
                cols["timestamp"].append(m["timestamp"])
                cols["yaw_gt"].append(m["yaw_gt"])
                cols["track_id"].append(m["track_id"])
                cols["log_id"].append(m["log_id"])
                cols["example_id"].append(m["example_id"])
            total += len(idx)
        if verbose and (li + 1) % 10 == 0:
            print(f"  scored {li+1}/{len(logs)} logs, {total} observations",
                  flush=True)
        scored_logs = li + 1
        # A1 scores EVERY cached observation by default: the population estimate
        # is the whole point of this experiment, so truncating it would bias the
        # very quantity being measured.  ``max_observations`` exists only for
        # smoke tests, and stops at a log boundary so tracks stay whole.
        if max_observations and total >= max_observations:
            break
    out = {}
    for k, v in cols.items():
        if not v:
            out[k] = np.array([])
        elif isinstance(v[0], np.ndarray):
            out[k] = np.concatenate(v)
        else:
            out[k] = np.asarray(v)
    return out, {"n_logs_in_cache": len(logs), "n_logs_scored": scored_logs,
                 "n_observations": total, "cache_dir": cache_dir,
                 "n_points_resampled": n_points,
                 "truncated_by_max_observations": bool(
                     max_observations and total >= max_observations)}


def _stratify(d, score_key, by, edges_q=(0.0, 0.25, 0.5, 0.75, 1.0)):
    """``P(s<t)`` within quantile strata of a covariate (plan §5, §21)."""
    v = d[by]
    edges = np.unique(np.quantile(v, edges_q))
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (v >= lo) & (v <= hi)
        if sel.sum() < 20:
            continue
        s = d[score_key][sel]
        rows.append({
            "covariate": by, "range": [float(lo), float(hi)],
            "n": int(sel.sum()),
            "median_score": float(np.median(s)),
            "frac_below_0.02": float((s < 0.02).mean()),
            "frac_below_0.05": float((s < 0.05).mean()),
            "frac_below_0.1": float((s < 0.1).mean()),
        })
    return rows


def run(*, seed=0, device=None, out_root="runs", quick=False,
        final=False, allow_dirty=False, category="vehicle",
        cache_dir=DEFAULT_CACHE, n_points=256, min_points=1,
        max_observations=None):
    device = "cpu"
    if quick:
        max_observations = max_observations or 5000
    cfg = dict(experiment="waymo_population", seed=seed, device=device,
               dataset="waymo", dataset_version="2.0.1", split="validation",
               category=category.upper(), n_points_resampled=n_points,
               min_points=min_points, thresholds=list(THRESHOLDS),
               degeneracy_score="s_yaw = (l1-l2)/(l1+l2) on horizontal covariance")
    man = RunManifest(f"waymo-population-{category}", cfg, seed, root=out_root, final=final, allow_dirty=allow_dirty)
    fig_dir = os.path.dirname(man.path("figures", ".keep"))
    man.write()          # provenance first: a later error must not lose it

    d, info = load_scores(cache_dir, n_points=n_points, min_points=min_points,
                          max_observations=max_observations, seed=seed,
                          device=device)
    n = d["s_yaw"].size
    print(f"[waymo-population] {n} observations, "
          f"{len(set(d['track_id'].tolist()))} tracks, "
          f"{info['n_logs_scored']} of {info['n_logs_in_cache']} logs scored",
          flush=True)

    _STR = ("track_id", "log_id", "example_id")
    np.savez_compressed(
        man.path("per_example", "waymo_scores.npz"),
        **{k: v for k, v in d.items() if k not in _STR},
        **{k: d[k].astype("U") for k in _STR})

    results = {
        "data": {**info, "n_tracks": int(len(set(d["track_id"].tolist()))),
                 "n_observations_scored": int(n),
                 "point_count_quantiles": {f"q{q}": float(np.quantile(d["n_points"], q))
                                           for q in (0.1, 0.5, 0.9, 1.0)},
                 "range_quantiles": {f"q{q}": float(np.quantile(d["range_m"], q))
                                     for q in (0.1, 0.5, 0.9, 1.0)}},
        "threshold_sweep_s_yaw": threshold_sweep(d["s_yaw"], THRESHOLDS),
        "threshold_sweep_s_sign": threshold_sweep(d["s_sign"], THRESHOLDS),
        "threshold_sweep_s_joint": threshold_sweep(d["s_joint"], THRESHOLDS),
        "quantiles_s_yaw": {f"q{q}": float(np.quantile(d["s_yaw"], q))
                            for q in (0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.9)},
        # track-clustered CIs: frames of one track are strongly correlated
        "frac_below_0.02_ci_track_clustered": grouped_bootstrap_ci(
            (d["s_yaw"] < 0.02).astype(float), d["track_id"], n_boot=500, seed=seed),
        "frac_below_0.05_ci_track_clustered": grouped_bootstrap_ci(
            (d["s_yaw"] < 0.05).astype(float), d["track_id"], n_boot=500, seed=seed),
        "stratified": {
            by: _stratify(d, "s_yaw", by)
            for by in ("range_m", "n_points", "length", "track_length",
                       "num_lidar_points_in_box")},
        "confounders": {
            f"spearman(s_yaw, {c})": spearman_ci(d["s_yaw"], d[c], n_boot=300,
                                                 seed=seed, groups=d["track_id"])
            for c in ("n_points", "range_m", "length", "width")},
        "sign_vs_gap": {
            "spearman(s_yaw, s_sign)": spearman_ci(d["s_yaw"], d["s_sign"],
                                                   n_boot=300, seed=seed,
                                                   groups=d["track_id"]),
            "frac_sign_is_the_nearer_channel":
                float((d["s_sign"] < d["s_yaw"]).mean()),
            "note": ("a hard yaw canonicalizer tears by axis exchange OR by "
                     "180-degree sign flip; this reports which channel is "
                     "typically nearer, i.e. which failure a real object is "
                     "actually close to"),
        },
    }

    # per-track minimum: does a *track* ever visit the near-singular region even
    # if most of its frames do not?  This is the quantity that matters for A3.
    tracks = {}
    for tid, s in zip(d["track_id"], d["s_yaw"]):
        tracks[tid] = min(tracks.get(tid, np.inf), float(s))
    tmin = np.array(list(tracks.values()))
    results["per_track_minimum"] = {
        "n_tracks": int(tmin.size),
        "threshold_sweep": threshold_sweep(tmin, THRESHOLDS),
        "median_min_s_yaw": float(np.median(tmin)),
        "note": ("fraction of TRACKS whose closest approach to Sigma is below "
                 "t -- a track that dips near Sigma once can tear once, which "
                 "is what temporal analysis (A3) picks up even when the "
                 "per-frame fraction is small"),
    }

    man.save_json(results, "waymo_population.json")

    # --- figures ---------------------------------------------------------
    rq = np.quantile(d["range_m"], [0.33, 0.66])
    pq = np.quantile(d["n_points"], [0.33, 0.66])
    report.plot_cdf(
        {"all observations": d["s_yaw"],
         f"near (<{rq[0]:.0f} m)": d["s_yaw"][d["range_m"] < rq[0]],
         f"far (>{rq[1]:.0f} m)": d["s_yaw"][d["range_m"] > rq[1]],
         f"sparse (<{pq[0]:.0f} pts)": d["s_yaw"][d["n_points"] < pq[0]],
         f"dense (>{pq[1]:.0f} pts)": d["s_yaw"][d["n_points"] > pq[1]]},
        os.path.join(fig_dir, "fig1_waymo_singular_mass.png"),
        xlabel="$s_{yaw} = (\\lambda_1-\\lambda_2)/(\\lambda_1+\\lambda_2)$",
        title="Figure 1a: Waymo near-singular mass, $P(s_{yaw}<t)$",
        thresholds=(0.02, 0.05))
    report.plot_cdf(
        {"$s_{yaw}$ (axis exchange)": d["s_yaw"],
         "sign moment (180$^\\circ$ flip)": d["s_sign"],
         "$s_{joint}$ (nearer of the two)": d["s_joint"],
         "per-track minimum $s_{yaw}$": tmin},
        os.path.join(fig_dir, "waymo_score_channels.png"),
        xlabel="score", title="Which yaw failure channel is nearer?")

    # --- report ----------------------------------------------------------
    sw = {r["threshold"]: r for r in results["threshold_sweep_s_yaw"]}
    tw = {r["threshold"]: r for r in results["per_track_minimum"]["threshold_sweep"]}
    rows = ["| $t$ | $P(s_{yaw}<t)$ per observation | n | $P(\\min_t s_{yaw}<t)$ per track |",
            "|---|---|---|---|"]
    for t in THRESHOLDS:
        rows.append(f"| {t} | {sw[t]['fraction_below']:.3%} | {sw[t]['n_below']} | "
                    f"{tw[t]['fraction_below']:.3%} |")
    st_rows = ["| covariate | range | n | median $s_{yaw}$ | $P(<0.02)$ | $P(<0.05)$ |",
               "|---|---|---|---|---|---|"]
    for by, rs in results["stratified"].items():
        for r in rs:
            st_rows.append(f"| {by} | {r['range'][0]:.4g}-{r['range'][1]:.4g} | "
                           f"{r['n']} | {r['median_score']:.4f} | "
                           f"{r['frac_below_0.02']:.3%} | {r['frac_below_0.05']:.3%} |")
    cf = results["confounders"]
    cf_rows = ["| covariate | Spearman with $s_{yaw}$ | CI95 | n tracks |",
               "|---|---|---|---|"]
    for k, v in cf.items():
        cf_rows.append(f"| {k.split(',')[1].strip(' )')} | {v['spearman']:.3f} | "
                       f"[{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] | "
                       f"{v.get('n_groups', 0)} |")

    ci2 = results["frac_below_0.02_ci_track_clustered"]
    body = (
        f"**{n:,} vehicle observations** across "
        f"{results['data']['n_tracks']:,} tracks in "
        f"{info['n_logs_scored']} of {info['n_logs_in_cache']} Waymo v2.0.1 "
        f"validation segments scored. Point counts per crop: median "
        f"{results['data']['point_count_quantiles']['q0.5']:.0f}, "
        f"p10 {results['data']['point_count_quantiles']['q0.1']:.0f}, "
        f"p90 {results['data']['point_count_quantiles']['q0.9']:.0f}.\n\n"
        f"$s_{{yaw}}$ is dimensionless, so it is comparable across object size "
        f"and sensor range -- necessary because both are controlled for below.\n\n"
        + "\n".join(rows) +
        f"\n\nTrack-clustered bootstrap CI on $P(s_{{yaw}}<0.02)$: "
        f"**{ci2['mean']:.3%}** CI "
        f"[{ci2['ci95'][0]:.3%}, {ci2['ci95'][1]:.3%}] over {ci2['n_groups']} "
        f"tracks. The cluster bootstrap is the honest interval here: frames "
        f"within a track are strongly correlated, so the effective sample size "
        f"is the number of tracks, not of frames.\n\n"
        "### Which failure channel is nearer?\n\n"
        f"The sign-rule statistic is the nearer channel for "
        f"{results['sign_vs_gap']['frac_sign_is_the_nearer_channel']:.1%} of "
        f"observations, so the yaw singular set is **not** adequately described "
        f"by the eigengap alone.\n\n"
        "### Stratification (plan §5)\n\n" + "\n".join(st_rows) +
        "\n\n### Confounders (plan §21)\n\n"
        "A degeneracy effect that is really a sparsity effect would show up as a "
        "strong correlation here; these are the quantities the A2/A3 analyses "
        "must control for.\n\n" + "\n".join(cf_rows))
    report.write_markdown(man.path("REPORT.md"),
                          "Experiment A1 - Waymo population geometry",
                          [("Results", body)])
    man.write()
    print(f"[waymo-population] wrote {man.dir}")
    print("\n".join(rows))
    return man.dir
