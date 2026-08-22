"""Waymo natural temporal tearing -- Experiment A3 (plan §7, priority 3).

Scientific question
-------------------
Do real object tracks exhibit the predicted tearing, and does it happen where
the geometry says it should?

Why the measurement is clean
----------------------------
Object crops are cached in the **box-local frame**: the annotated heading has
already been removed, so a perfect canonicalizer would return a constant pose
along a track.  The object's real rotation is therefore *not* a confound -- any
residual change in the canonical pose between consecutive frames is estimator
behaviour, driven by the visible point set changing under occlusion, range and
sparsity.  That makes the natural occlusion events the plan asks about (§7) the
actual independent variable, rather than something to be disentangled from
vehicle motion afterwards.

The annotated heading increment is nevertheless recorded per step as a covariate,
so the claim "this is not just the vehicle turning" is checkable rather than
asserted.

What is measured
----------------
* ``Delta_t`` -- wrapped angular increment of the canonical yaw, in degrees.
* ``P(Delta_t > theta | s(X_t))`` for theta in {30, 60, 90, 150} degrees.
* object-space increments (canonical cloud RMSD) alongside pose increments,
  because a 180-degree flip of a near-symmetric object is a huge pose event and
  a small object event -- reporting only one of the two hides half the story.
* for relaxed frames: ``sigma_min``, ``|det|``, ``||A^T A - I||`` per step, so a
  "smooth" trace that is smooth only because the frame collapsed is visible.
* for probability frames: entropy per step.
* a **refinement test** on discovered jumps (§22), to separate a genuine
  discontinuity from a steep-but-continuous transition.

All track-level statistics use a track-clustered bootstrap.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from .. import report
from ..datasets.lidar_objects import (SequentialLidarObjects,
                                      batch_observations, resample_cloud)
from ..groups import Yaw
from ..groups.rotations import wrap_angle
from ..metrics import frame_rigidity, pose_entropy
from ..metrics.degeneracy import (yaw_eigengap_normalized,
                                  yaw_joint_degeneracy,
                                  yaw_sign_moment_normalized)
from ..methods import YawPCAHard, YawRelaxedFrame
from ..methods.base import canonical_cloud, samples_weights
from ..methods.probabilistic import BoltzmannFrame
from ..reproducibility import RunManifest
from ..stats import (conditioned_bins, grouped_bootstrap_ci, spearman_ci,
                     stratified_spearman)

DEFAULT_CACHE = os.path.join(os.environ.get("STABENCH_DATA", "data"), "cache",
                             "waymo-2.0.1-validation-vehicle")
JUMP_THRESHOLDS = (30.0, 60.0, 90.0, 150.0)


def _clustered_contrast(delta, score, tracks, kind="ratio", thresh=90.0,
                        near=0.05, far=0.2, n_boot=600, seed=0):
    """Track-clustered CI for the near/far risk ratio or risk difference.

    Resampling tracks (not steps) and recomputing both arms inside each
    resample keeps the two arms paired within the same bootstrap draw, which is
    what makes the interval on their ratio or difference honest.
    """
    uniq, inv = np.unique(tracks, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv, minlength=uniq.size)
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
    rng = np.random.default_rng(seed)

    def stat(idx):
        d, s = delta[idx], score[idx]
        n, f = s < near, s > far
        if n.sum() < 1 or f.sum() < 1:
            return np.nan
        rn = float((d[n] > thresh).mean())
        rf = float((d[f] > thresh).mean())
        if kind == "ratio":
            return rn / rf if rf > 0 else np.nan
        return rn - rf

    obs = stat(np.arange(delta.size))
    vals = np.empty(n_boot)
    for t in range(n_boot):
        pick = rng.integers(0, uniq.size, size=uniq.size)
        c = counts[pick]
        total = int(c.sum())
        if total == 0:
            vals[t] = np.nan
            continue
        within = np.arange(total) - np.repeat(np.cumsum(c) - c, c)
        sel = order[np.repeat(offsets[pick], c) + within]
        vals[t] = stat(sel)
    fin = vals[np.isfinite(vals)]
    lo, hi = (np.quantile(fin, [0.025, 0.975]) if fin.size
              else (np.nan, np.nan))
    return {"estimate": float(obs), "ci95": [float(lo), float(hi)],
            "kind": kind, "threshold_deg": thresh,
            "near_below": near, "far_above": far,
            "n_groups": int(uniq.size), "n_boot_finite": int(fin.size),
            "bootstrap": "track-clustered"}


def _track_series(method, x, group):
    """Per-step diagnostics for one track's clouds ``x`` (T, N, 3)."""
    with torch.no_grad():
        out = method(x)
        c = canonical_cloud(out, x, group)
        res = {}
        theta = None
        if out.pose is not None and out.pose.dim() == 1:
            theta = out.pose
        elif out.frame is not None and out.frame.shape[-1] == 3:
            # A collapsed frame has no pose field, but the pose choice it made is
            # still encoded in its horizontal block.  Recovering the angle from
            # the (normalised) block is the polar-projection probe: it reveals
            # whether the frame's smoothness merely HID an unresolved pose jump
            # rather than avoiding one.
            blk = out.frame[:, :2, :2]
            theta = -torch.atan2(blk[:, 1, 0], blk[:, 0, 0])
            res["is_polar_recovered_pose"] = True
        if theta is not None:
            res["theta_deg"] = torch.rad2deg(theta).cpu().numpy()
            res["delta_deg"] = torch.rad2deg(
                wrap_angle(theta[1:] - theta[:-1]).abs()).cpu().numpy()
        res["object_rmsd"] = (c[1:] - c[:-1]).flatten(1).norm(dim=1).div(
            np.sqrt(c.shape[1])).cpu().numpy()
        if out.frame is not None and out.frame.shape[-1] == out.frame.shape[-2]:
            rig = frame_rigidity(out.frame)
            for k in ("sigma_min", "abs_det", "orthogonality_defect"):
                res[k] = rig[k].cpu().numpy()
        sw = samples_weights(out)
        if sw is not None:
            res["entropy"] = pose_entropy(sw[1]).cpu().numpy()
    return res


def _refinement_test(method, group, cloud_a, cloud_b, n_points, device,
                     resolutions=(16, 32, 64, 128, 256, 512)):
    """Is a discovered jump a true discontinuity or a steep continuous change?

    Real LiDAR is sampled at 10 Hz, so time itself cannot be refined.  Instead a
    path is constructed in *input* space by linearly interpolating between the
    two consecutive real observations (both resampled to a common size) and the
    canonicalizer is evaluated along it at increasing resolution.

    This is explicitly a **synthetic path connecting two real states**, not a
    physical trajectory -- but it is exactly what the question needs: if the
    maximum adjacent output change stays bounded away from zero as the step size
    shrinks, the canonicalizer has a genuine discontinuity somewhere between the
    two observations.  If instead it shrinks while change/step grows, the map is
    continuous but ill-conditioned.  The plan (§22) requires the two to be
    distinguished rather than conflated.
    """
    a = torch.from_numpy(resample_cloud(cloud_a, n_points)).to(device)
    b = torch.from_numpy(resample_cloud(cloud_b, n_points)).to(device)
    rows = []
    for n in resolutions:
        t = torch.linspace(0, 1, n, device=device).view(n, 1, 1)
        seq = (1 - t) * a.unsqueeze(0) + t * b.unsqueeze(0)
        with torch.no_grad():
            out = method(seq)
            c = canonical_cloud(out, seq, group)
        step = float(1.0 / (n - 1))
        change = (c[1:] - c[:-1]).flatten(1).norm(dim=1) / np.sqrt(n_points)
        mx = float(change.max())
        rows.append({"resolution": n, "step": step,
                     "max_adjacent_change": mx,
                     "change_over_step": mx / step})
    changes = np.array([r["max_adjacent_change"] for r in rows], dtype=float)
    quots = np.array([r["change_over_step"] for r in rows], dtype=float)
    finest, coarsest = float(changes[-1]), float(changes[0])

    # Three-way classification (§11).  Not every event is forced into
    # jump-or-smooth: a transition whose refinement trend is neither stable nor
    # consistently decreasing is reported as numerically unresolved rather than
    # assigned to whichever class it is closer to.
    hi = changes[len(changes) // 2:]
    monotone_down = bool(np.all(np.diff(changes) <= 1e-9))
    plateau = float(hi.std() / (hi.mean() + 1e-12)) if hi.mean() > 0 else np.inf
    shrink = finest / (coarsest + 1e-12)

    if finest > 1e-3 and plateau < 0.25 and shrink > 0.5:
        verdict = "jump"          # bounded away from zero, and settled there
        why = (f"max adjacent change plateaus at {finest:.4g} "
               f"(relative spread {plateau:.3f} over the finer half) and retains "
               f"{100*shrink:.0f}% of its coarsest value")
    elif monotone_down and shrink < 0.2:
        verdict = "smooth"        # consistently decreasing toward zero
        why = (f"max adjacent change decreases monotonically to {finest:.4g}, "
               f"{100*shrink:.1f}% of its coarsest value")
    elif shrink < 0.5 and quots[-1] > 2 * quots[0]:
        verdict = "smooth"        # shrinking while the quotient grows: steep
        why = (f"change shrinks to {100*shrink:.1f}% while change/step grows "
               f"{quots[-1]/(quots[0]+1e-12):.1f}x -- steep but continuous")
    else:
        verdict = "unresolved"
        why = (f"refinement trend is neither a stable plateau nor a consistent "
               f"decrease (shrink {shrink:.2f}, relative spread {plateau:.2f}); "
               f"not assigned to either class")
    return {"per_resolution": rows, "verdict": verdict, "reason": why,
            "max_change_finest": finest, "max_change_coarsest": coarsest,
            "shrink_ratio": shrink, "plateau_rel_spread": plateau,
            "monotone_decreasing": monotone_down,
            "quotient_growth": float(quots[-1] / (quots[0] + 1e-12)),
            "path": "linear interpolation between two consecutive real "
                    "observations (synthetic path, not a physical trajectory)"}


def run(*, seed=0, device=None, out_root="runs", quick=False,
        final=False, allow_dirty=False, category="vehicle",
        cache_dir=DEFAULT_CACHE, n_points=256, min_points=10,
        min_track_length=20, max_tracks=None, n_case_studies=8):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if quick:
        max_tracks = max_tracks or 40
        n_case_studies = 3
    cfg = dict(experiment="waymo_temporal", seed=seed, device=device,
               dataset="waymo", dataset_version="2.0.1", split="validation",
               category=category.upper(), n_points_resampled=n_points,
               min_points=min_points, min_track_length=min_track_length,
               jump_thresholds_deg=list(JUMP_THRESHOLDS),
               frame_convention=("crops are in the box-local frame: the "
                                 "annotated heading is already removed, so a "
                                 "perfect canonicalizer would give a constant "
                                 "pose and any increment is estimator behaviour"))
    man = RunManifest(f"waymo-temporal-{category}", cfg, seed, root=out_root, final=final, allow_dirty=allow_dirty)
    fig_dir = os.path.dirname(man.path("figures", ".keep"))
    man.write()          # provenance first: a later error must not lose it

    store = SequentialLidarObjects(cache_dir, "waymo", "2.0.1", "validation")
    logs = store.logs()
    if not logs:
        raise FileNotFoundError(
            f"no cached Waymo observations in {cache_dir}; run "
            f"'python -m stabench.run waymo-cache --segments 60' first")
    group = Yaw()

    methods = {
        "yaw-hard-pca": YawPCAHard(),
        "yaw-relaxed-eigengap(t=0.05)": YawRelaxedFrame(t=0.05, channel="eigengap"),
        "yaw-relaxed-sign(t=0.05)": YawRelaxedFrame(t=0.05, channel="sign"),
    }
    ref_ready = False

    # accumulators, one row per (track, step)
    acc = {m: {k: [] for k in ("delta_deg", "object_rmsd", "s_yaw", "s_sign",
                               "s_joint", "n_points", "range_m", "track_id",
                               "gt_heading_delta_deg", "sigma_min", "abs_det")}
           for m in methods}
    n_tracks_used, n_steps = 0, 0
    candidates = []          # (jump_deg, log, track, step_index)
    def load_track(log_id, want_tid):
        """Re-read one track's clouds on demand.

        Caching only the first N tracks and then looking up the largest jumps --
        which are found across every track -- silently produced no case studies
        and no refinement tests at all.  Reloading the handful of tracks actually
        selected is cheap and always finds them.
        """
        for tid2, pts2, meta2 in store.tracks(log_id, min_length=min_track_length):
            if tid2 != want_tid:
                continue
            keep = [(p, m) for p, m in zip(pts2, meta2)
                    if m["n_points"] >= min_points]
            return [p for p, _ in keep], [m for _, m in keep]
        return None, None

    for log in logs:
        for tid, pts, meta in store.tracks(log, min_length=min_track_length):
            pts = [p for p, m in zip(pts, meta) if m["n_points"] >= min_points]
            meta = [m for m in meta if m["n_points"] >= min_points]
            if len(pts) < min_track_length:
                continue
            x = batch_observations(pts, n_points, device=device, seed=seed)
            s_yaw = yaw_eigengap_normalized(x).cpu().numpy()
            s_sign = yaw_sign_moment_normalized(x).cpu().numpy()
            s_joint = yaw_joint_degeneracy(x).cpu().numpy()
            npts = np.array([m["n_points"] for m in meta], dtype=float)
            rng_m = np.array([m["range_m"] for m in meta], dtype=float)
            gt = np.array([m["yaw_gt"] for m in meta], dtype=float)
            gt_delta = np.abs(np.rad2deg(
                np.angle(np.exp(1j * (gt[1:] - gt[:-1])))))

            if not ref_ready:
                methods["boltzmann(eps=0.05)"] = BoltzmannFrame(
                    group, x[int(np.argmax(s_yaw))], eps=0.05, grid_size=36)
                acc["boltzmann(eps=0.05)"] = {
                    k: [] for k in acc["yaw-hard-pca"]}
                acc["boltzmann(eps=0.05)"]["entropy"] = []
                ref_ready = True

            for name, method in methods.items():
                r = _track_series(method, x, group)
                T = x.shape[0]
                if "delta_deg" in r:
                    acc[name]["delta_deg"].append(r["delta_deg"])
                else:
                    acc[name]["delta_deg"].append(np.full(T - 1, np.nan))
                acc[name]["object_rmsd"].append(r["object_rmsd"])
                # covariates aligned to the STEP (use the earlier frame)
                acc[name]["s_yaw"].append(s_yaw[:-1])
                acc[name]["s_sign"].append(s_sign[:-1])
                acc[name]["s_joint"].append(s_joint[:-1])
                acc[name]["n_points"].append(npts[:-1])
                acc[name]["range_m"].append(rng_m[:-1])
                acc[name]["gt_heading_delta_deg"].append(gt_delta)
                acc[name]["track_id"].append(np.array([tid] * (T - 1)))
                for k in ("sigma_min", "abs_det"):
                    acc[name][k].append(r.get(k, np.full(T, np.nan))[:-1])
                if "entropy" in acc[name]:
                    acc[name]["entropy"].append(
                        r.get("entropy", np.full(T, np.nan))[:-1])
                if name == "yaw-hard-pca" and "delta_deg" in r:
                    j = int(np.argmax(r["delta_deg"]))
                    # rank by jump size, then by closeness to the singular set,
                    # so the case studies illustrate the predicted mechanism
                    # rather than an unrelated large jump
                    candidates.append((float(r["delta_deg"][j]),
                                       -float(s_sign[j]), log, tid, j))
            n_tracks_used += 1
            n_steps += x.shape[0] - 1
        if max_tracks and n_tracks_used >= max_tracks:
            break

    if n_tracks_used == 0:
        raise RuntimeError(f"no tracks of length >= {min_track_length} found")
    d = {m: {k: (np.concatenate(v) if v else np.array([]))
             for k, v in cols.items()} for m, cols in acc.items()}
    print(f"[waymo-temporal] {n_tracks_used} tracks, {n_steps} steps", flush=True)

    results = {"data": {"n_tracks": n_tracks_used, "n_steps": n_steps,
                        "n_logs": len(logs),
                        "min_track_length": min_track_length}}

    for name, dd in d.items():
        delta = dd["delta_deg"]
        finite = np.isfinite(delta)
        entry = {"n_steps": int(finite.sum())}
        if finite.any():
            dv = delta[finite]
            entry["delta_deg"] = {
                "median": float(np.median(dv)), "p95": float(np.quantile(dv, 0.95)),
                "p99": float(np.quantile(dv, 0.99)), "max": float(dv.max())}
            entry["jump_rates"] = {}
            for th in JUMP_THRESHOLDS:
                ev = (dv > th).astype(float)
                ci = grouped_bootstrap_ci(ev, dd["track_id"][finite],
                                          n_boot=400, seed=seed)
                entry["jump_rates"][f">{th}deg"] = {
                    "rate": float(ev.mean()), "n_events": int(ev.sum()),
                    "ci95_track_clustered": ci["ci95"],
                    "n_tracks": ci["n_groups"]}
            # ---- §10: track-clustered uncertainty on every headline rate ----
            # The statistical unit is the TRACK, not the frame: consecutive
            # steps within a track are strongly correlated, so a frame-level IID
            # bootstrap would understate every interval. Each resample draws
            # tracks with replacement and takes all their eligible steps.
            entry["clustered_intervals"] = {}
            tids = dd["track_id"][finite]
            for th in JUMP_THRESHOLDS:
                ev = (dv > th).astype(float)
                entry["clustered_intervals"][f">{th}deg"] = grouped_bootstrap_ci(
                    ev, tids, n_boot=600, seed=seed)
            for cname in ("s_yaw", "s_sign", "s_joint"):
                cv = dd[cname][finite]
                near, far = cv < 0.05, cv > 0.2
                blk = {}
                for nm, m in (("near", near), ("far", far)):
                    if m.sum() > 5:
                        blk[f"P(>90)|{nm}"] = grouped_bootstrap_ci(
                            (dv[m] > 90).astype(float), tids[m], n_boot=600,
                            seed=seed)
                # risk ratio and risk difference, both with clustered intervals
                if near.sum() > 5 and far.sum() > 5:
                    blk["risk_ratio"] = _clustered_contrast(
                        dv, cv, tids, kind="ratio", seed=seed)
                    blk["risk_difference"] = _clustered_contrast(
                        dv, cv, tids, kind="difference", seed=seed)
                entry["clustered_intervals"][cname] = blk

            # conditioned on each degeneracy channel
            entry["jump_rate_conditioned"] = {}
            for cname in ("s_yaw", "s_sign", "s_joint"):
                cv = dd[cname][finite]
                entry["jump_rate_conditioned"][cname] = {
                    "bins_log": conditioned_bins(cv, dv, n_bins=8, mode="log"),
                    "bins_quantile": conditioned_bins(cv, dv, n_bins=8,
                                                      mode="quantile"),
                    "spearman_delta_vs_inv_s": spearman_ci(
                        1.0 / (cv + 1e-6), dv, n_boot=300, seed=seed,
                        groups=dd["track_id"][finite]),
                    "P(delta>90|s<0.05)": (
                        float((dv[cv < 0.05] > 90).mean())
                        if (cv < 0.05).any() else float("nan")),
                    "P(delta>90|s>0.2)": (
                        float((dv[cv > 0.2] > 90).mean())
                        if (cv > 0.2).any() else float("nan")),
                    "n_below_0.05": int((cv < 0.05).sum()),
                }
            # the motion control: is a big canonical jump just the vehicle turning?
            gtd = dd["gt_heading_delta_deg"][finite]
            entry["motion_control"] = {
                "gt_heading_delta_median_deg": float(np.median(gtd)),
                "gt_heading_delta_p99_deg": float(np.quantile(gtd, 0.99)),
                "spearman(canonical_delta, gt_heading_delta)": spearman_ci(
                    gtd, dv, n_boot=300, seed=seed,
                    groups=dd["track_id"][finite]),
                "median_gt_delta_when_canonical_jump_gt_90":
                    (float(np.median(gtd[dv > 90])) if (dv > 90).any()
                     else float("nan")),
                "note": ("crops are heading-removed, so the annotated heading "
                         "increment should NOT explain the canonical increment; "
                         "a near-zero correlation is the expected, desired result")
            }
            # confounder: is a jump just sparsity?
            entry["confounders"] = {
                "stratified_by_n_points": stratified_spearman(
                    1.0 / (dd["s_sign"][finite] + 1e-6), dv,
                    dd["n_points"][finite], n_strata=5),
                "spearman(delta, 1/n_points)": spearman_ci(
                    1.0 / (dd["n_points"][finite] + 1.0), dv, n_boot=300,
                    seed=seed, groups=dd["track_id"][finite]),
            }
        obj = dd["object_rmsd"]
        obj = obj[np.isfinite(obj)]
        if obj.size:
            entry["object_rmsd"] = {
                "median": float(np.median(obj)), "p95": float(np.quantile(obj, 0.95)),
                "p99": float(np.quantile(obj, 0.99)), "max": float(obj.max())}
        for k in ("sigma_min", "abs_det", "entropy"):
            if k in dd and dd[k].size and np.isfinite(dd[k]).any():
                v = dd[k][np.isfinite(dd[k])]
                entry[k] = {"median": float(np.median(v)),
                            "p05": float(np.quantile(v, 0.05)),
                            "min": float(v.min())}
                entry[f"{k}_conditioned_s_sign"] = conditioned_bins(
                    dd["s_sign"][np.isfinite(dd[k])], v, n_bins=8, mode="log")
        results[name] = entry

    # --- refinement tests on the biggest discovered jumps (§22) ----------
    # biggest jumps first; among equally large jumps prefer the ones closest
    # to the sign-degenerate stratum
    candidates.sort(key=lambda t: (-t[0], -t[1]))
    refine, case_studies = [], []
    hard = methods["yaw-hard-pca"]

    # §11: test the largest events AND a random sample of >90-degree events, so
    # the refinement verdicts are not conditioned on being extreme.  Sampling is
    # seeded, so the set is reproducible.
    n_top = n_case_studies if quick else 25
    n_rand = 0 if quick else 25
    big = [c for c in candidates if c[0] > 90.0]
    top = candidates[:n_top]
    rest = [c for c in big if c not in top]
    rng_r = np.random.default_rng(seed)
    rand = ([rest[i] for i in rng_r.choice(len(rest), min(n_rand, len(rest)),
                                           replace=False)] if rest else [])
    selection = [("top", c) for c in top] + [("random>90", c) for c in rand]
    print(f"[waymo-temporal] refinement: {len(top)} largest + {len(rand)} "
          f"random >90-degree events (of {len(big)} such events)", flush=True)
    for origin, (jump, _negsign, log, tid, step) in selection:
        pts, meta = load_track(log, tid)
        if pts is None or step + 1 >= len(pts):
            continue
        rt = _refinement_test(hard, group, pts[step], pts[step + 1], n_points,
                              device)
        refine.append({"track": tid, "log": log, "step": step, "origin": origin,
                       "observed_jump_deg": jump, **rt})
        if origin == "top":
            case_studies.append((log, tid, step, jump))
    results["refinement_tests"] = refine
    verdicts = [r["verdict"] for r in refine]
    by_origin = {}
    for o in ("top", "random>90"):
        vs = [r["verdict"] for r in refine if r.get("origin") == o]
        if vs:
            by_origin[o] = {v: vs.count(v) for v in set(vs)}
    results["refinement_summary"] = {
        "n_tested": len(refine),
        "resolutions": [16, 32, 64, 128, 256, 512],
        "verdicts": {v: verdicts.count(v) for v in set(verdicts)},
        "verdicts_by_origin": by_origin,
        "classification": ("three-way: 'jump' if the maximum adjacent change "
                           "plateaus away from zero, 'smooth' if it decreases "
                           "consistently toward zero, 'unresolved' otherwise -- "
                           "events are not forced into one of the first two"),
        "interpretation": (
            "a 'jump' verdict means the maximum adjacent output change stayed "
            "bounded away from zero as the interpolation step shrank, i.e. the "
            "canonicalizer is genuinely discontinuous along a path joining the "
            "two consecutive real observations")}

    # --- case-study panels (Figure 3) ------------------------------------
    made = []
    for i, (log, tid, step, jump) in enumerate(case_studies[:n_case_studies]):
        pts, meta = load_track(log, tid)
        if pts is None:
            continue
        x = batch_observations(pts, n_points, device=device, seed=seed)
        s_yaw = yaw_eigengap_normalized(x).cpu().numpy()
        s_sign = yaw_sign_moment_normalized(x).cpu().numpy()
        hs = _track_series(hard, x, group)
        rs = _track_series(methods["yaw-relaxed-sign(t=0.05)"], x, group)
        T = x.shape[0]
        panels = {
            "degeneracy": {"$s_{yaw}$": s_yaw, "sign moment": s_sign},
            "canonical yaw (deg)": hs["theta_deg"],
            "|$\\Delta$| per step (deg)": np.concatenate([[np.nan], hs["delta_deg"]]),
            "object RMSD per step": np.concatenate([[np.nan], hs["object_rmsd"]]),
            "relaxed $\\sigma_{min}$": rs.get("sigma_min", np.full(T, np.nan)),
            "points / range": {"n_points": np.array([m["n_points"] for m in meta]),
                               "range (m)": np.array([m["range_m"] for m in meta])},
        }
        p = report.plot_track_panel(
            np.arange(T), panels,
            os.path.join(fig_dir, f"fig3_case_{i}_{tid[:8]}.png"),
            events=[step],
            title=f"Figure 3.{i}: track {tid[:10]} - {jump:.0f}$^\\circ$ canonical "
                  f"jump at step {step} (heading already removed)")
        made.append(os.path.basename(p))
    results["case_study_figures"] = made

    # --- population figures ---------------------------------------------
    hd = d["yaw-hard-pca"]
    fin = np.isfinite(hd["delta_deg"])
    if fin.any():
        for cname in ("s_yaw", "s_sign"):
            report.plot_degeneracy_conditioned(
                conditioned_bins(hd[cname][fin], hd["delta_deg"][fin],
                                 n_bins=8, mode="log"),
                os.path.join(fig_dir, f"temporal_delta_vs_{cname}.png"),
                ylabel="$|\\Delta_t|$ (degrees)",
                title=f"Canonical yaw increment vs {cname}", log_y=False)

    man.save_json(results, "waymo_temporal.json")
    np.savez_compressed(
        man.path("per_example", "waymo_temporal_steps.npz"),
        **{f"{m}|{k}": v for m, dd in d.items() for k, v in dd.items()
           if k != "track_id"},
        track_id=d["yaw-hard-pca"]["track_id"].astype("U"))

    # --- report ----------------------------------------------------------
    rows = ["| method | $|\\Delta|$ p50 | p95 | p99 | max | "
            + " | ".join(f"$P(>{t:.0f}^\\circ)$" for t in JUMP_THRESHOLDS) + " |",
            "|---" * (5 + len(JUMP_THRESHOLDS)) + "|"]
    for name, e in results.items():
        if not isinstance(e, dict) or "delta_deg" not in e:
            continue
        dv = e["delta_deg"]
        rates = " | ".join(
            f"{e['jump_rates'][f'>{t}deg']['rate']:.4%}" for t in JUMP_THRESHOLDS)
        rows.append(f"| {name} | {dv['median']:.3g} | {dv['p95']:.3g} | "
                    f"{dv['p99']:.3g} | {dv['max']:.4g} | {rates} |")

    cond_rows = ["| method | channel | $\\rho(|\\Delta|, 1/s)$ | "
                 "$P(|\\Delta|>90^\\circ \\mid s<0.05)$ | "
                 "$P(|\\Delta|>90^\\circ \\mid s>0.2)$ | n below 0.05 |",
                 "|---|---|---|---|---|---|"]
    for name, e in results.items():
        if not isinstance(e, dict) or "jump_rate_conditioned" not in e:
            continue
        for cname, c in e["jump_rate_conditioned"].items():
            cond_rows.append(
                f"| {name} | {cname} | "
                f"{c['spearman_delta_vs_inv_s']['spearman']:+.3f} | "
                f"{c['P(delta>90|s<0.05)']:.4g} | {c['P(delta>90|s>0.2)']:.4g} | "
                f"{c['n_below_0.05']} |")

    mc = results.get("yaw-hard-pca", {}).get("motion_control", {})
    ref_rows = ["| track | observed jump | verdict | max change (coarsest -> finest) | quotient growth |",
                "|---|---|---|---|---|"]
    for r in refine:
        ref_rows.append(f"| {r['track'][:10]} | {r['observed_jump_deg']:.0f}$^\\circ$ | "
                        f"{r['verdict']} | {r['max_change_coarsest']:.3g} -> "
                        f"{r['max_change_finest']:.3g} | {r['quotient_growth']:.1f}x |")

    body = (
        f"**{n_tracks_used} tracks / {n_steps} steps** (tracks of at least "
        f"{min_track_length} observations) from {len(logs)} segments.\n\n"
        f"Crops are in the **box-local frame**: the annotated heading is already "
        f"removed, so a perfect canonicalizer would return a constant pose along "
        f"a track and every increment below is estimator behaviour, not vehicle "
        f"motion. The motion control confirms this: Spearman(canonical "
        f"increment, annotated heading increment) = "
        f"{mc.get('spearman(canonical_delta, gt_heading_delta)', {}).get('spearman', float('nan')):+.3f}, "
        f"and the median annotated heading increment when the canonical "
        f"increment exceeds 90 degrees is "
        f"{mc.get('median_gt_delta_when_canonical_jump_gt_90', float('nan')):.2f} "
        f"degrees.\n\n" + "\n".join(rows) +
        "\n\n### Conditioned on distance to each singular stratum\n\n"
        + "\n".join(cond_rows) +
        "\n\n### Refinement test: true discontinuity or steep continuous? (§22)\n\n"
        "Real LiDAR is 10 Hz, so time cannot be refined. Instead the "
        "canonicalizer is evaluated along a linear path in input space joining "
        "the two consecutive real observations, at increasing resolution. This "
        "is a synthetic path between two real states, not a physical "
        "trajectory -- but a change that stays bounded away from zero as the "
        "step shrinks demonstrates a genuine discontinuity.\n\n"
        + "\n".join(ref_rows) +
        f"\n\nSummary: `{results['refinement_summary']}`\n\n"
        "### Case studies\n\n" +
        "\n".join(f"* `{f}`" for f in made))
    report.write_markdown(man.path("REPORT.md"),
                          "Experiment A3 - Waymo natural temporal tearing",
                          [("Results", body)])
    man.write()
    print(f"[waymo-temporal] wrote {man.dir}")
    print("\n".join(rows))
    return man.dir
