"""Waymo degeneracy-conditioned sensitivity -- Experiment A2 (plan §6, priority 2).

Scientific question
-------------------
Is canonicalization instability **localized** to the neighbourhood of the
singular set, as the topology predicts?  And does that survive controlling for
the obvious confounders?

Method
------
For every symmetry method the fixed-radius sensitivity ``S_eps(X)`` is estimated
with the benchmark's existing unified estimator
(:func:`~stabench.metrics.sensitivity.robust_object_sensitivity`), which embeds
any output type as a Dirac measure in object space and is therefore comparable
across hard selectors, relaxed frames, finite frames and probability frames
alike.  Results are conditioned on ``s_yaw`` in both quantile and log bins with
p50/p95/p99 and per-bin counts, and for the hard selector the power law
``log S = a - alpha log s`` is fitted in log-log space with a bootstrap CI.

Two sensitivities are reported, deliberately:

* **object-space** -- the unified, cross-method-comparable quantity;
* **pose-space** (degrees of canonical yaw per unit input perturbation) -- because
  for a near-symmetric object a 180-degree pose flip is an enormous *pose* event
  but only a small *object* change, so object-space alone can hide a tear.

Confounder control (§21) is not decoration here: sparse, distant objects are
both more isotropic and noisier, so the headline correlation is re-computed
within strata of point count, range and object size.  If the effect vanishes
under stratification, that is reported as the result.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from .. import report
from ..datasets.lidar_objects import SequentialLidarObjects, batch_observations
from ..groups import Yaw
from ..metrics import robust_object_sensitivity
from ..metrics.degeneracy import (yaw_eigengap_normalized,
                                  yaw_joint_degeneracy,
                                  yaw_sign_moment_normalized)
from ..methods import (YawGroupAveraging, YawIdentity, YawPCAHard,
                       YawRelaxedFrame)
from ..methods.base import as_canonical_fn
from ..methods.probabilistic import BoltzmannFrame, FiniteFrame
from ..reproducibility import RunManifest
from ..stats import (conditioned_bins, grouped_bootstrap_ci, loglog_fit,
                     partial_spearman, spearman_ci, stratified_spearman)

DEFAULT_CACHE = os.path.join(os.environ.get("STABENCH_DATA", "data"), "cache",
                             "waymo-2.0.1-validation-vehicle")
# Total-norm perturbation radii in metres.  With N resampled points a total-norm
# radius r corresponds to a per-point RMS displacement of r/sqrt(N), so these
# span roughly 3 mm to 5 cm per point -- i.e. from below to above real LiDAR
# range noise.  Both conventions are recorded in the manifest.
RADII = (0.05, 0.2, 0.8)


def _pose_sensitivity(method, x, r, restarts=16, generator=None):
    """Worst-case change of the canonical **yaw angle** (degrees) per unit input.

    Deterministic pose methods only.  Measured as the wrapped angular difference,
    so a 180-degree flip registers as 180 degrees rather than as a tiny change
    in the wrapped representative.
    """
    from ..groups.rotations import wrap_angle
    with torch.no_grad():
        out0 = method(x)
        if out0.pose is None or out0.pose.dim() != 1:
            return None
        t0 = out0.pose
        B = x.shape[0]
        worst = torch.zeros(B, device=x.device)
        for _ in range(restarts):
            noise = torch.randn(x.shape, device=x.device, dtype=x.dtype,
                                generator=generator)
            flat = noise.reshape(B, -1)
            flat = flat / (flat.norm(dim=1, keepdim=True) + 1e-12) * r
            t1 = method(x + flat.reshape_as(x)).pose
            d = wrap_angle(t1 - t0).abs()
            worst = torch.maximum(worst, torch.nan_to_num(d))
        return torch.rad2deg(worst) / r


def _load(cache_dir, n_points, max_observations, min_points, seed, device):
    """Load a **uniform random sample** across all cached logs.

    Taking the first N observations would sample one or two logs -- a single
    scene, a single time of day, a handful of tracks -- and the resulting
    degeneracy distribution would not represent the dataset.  Sampling uniformly
    across every cached log keeps the sample representative and, importantly,
    keeps the near-degenerate tail proportionally represented.
    """
    store = SequentialLidarObjects(cache_dir, "waymo", "2.0.1", "validation")
    logs = store.logs()
    if not logs:
        raise FileNotFoundError(
            f"no cached Waymo observations in {cache_dir}; run "
            f"'python -m stabench.run waymo-cache --segments 60' first")
    clouds, meta = [], []
    for log in logs:
        pts, m = store.load_log(log)
        for p, mm in zip(pts, m):
            if mm["n_points"] >= min_points:
                clouds.append(p)
                meta.append(mm)
    n_total = len(clouds)
    if max_observations and n_total > max_observations:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n_total, max_observations, replace=False))
        clouds = [clouds[i] for i in idx]
        meta = [meta[i] for i in idx]
    x = batch_observations(clouds, n_points, device=device, seed=seed)
    return x, meta, len(logs), n_total


def run(*, seed=0, device=None, out_root="runs", quick=False,
        cache_dir=DEFAULT_CACHE, n_points=256, min_points=10,
        max_observations=6000, radii=RADII, restarts=16, batch=512):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if quick:
        max_observations = min(max_observations, 512)
        radii = (0.2,)
        restarts = 4
    cfg = dict(experiment="waymo_sensitivity", seed=seed, device=device,
               dataset="waymo", dataset_version="2.0.1", split="validation",
               category="VEHICLE", n_points_resampled=n_points,
               min_points=min_points, max_observations=max_observations,
               radii_total_norm_m=list(radii),
               radii_per_point_rms_m=[float(r / np.sqrt(n_points)) for r in radii],
               restarts=restarts,
               sensitivity_estimator="robust_object_sensitivity (Dirac-embedded, "
                                     "gradient-free, multi-restart)")
    man = RunManifest("waymo-sensitivity", cfg, seed, root=out_root)
    fig_dir = os.path.dirname(man.path("figures", ".keep"))
    man.write()          # provenance first: a later error must not lose it
    gen = torch.Generator(device=device).manual_seed(seed)

    x, meta, n_logs, n_total_available = _load(
        cache_dir, n_points, max_observations, min_points, seed, device)
    n = x.shape[0]
    group = Yaw()
    s_yaw = yaw_eigengap_normalized(x).cpu().numpy()
    s_sign = yaw_sign_moment_normalized(x).cpu().numpy()
    s_joint = yaw_joint_degeneracy(x).cpu().numpy()
    # A hard yaw canonicalizer has TWO distinct singular strata and A1 showed
    # that for vehicles the sign stratum is by far the nearer one (a car
    # silhouette is close to front-back symmetric, so the third moment nearly
    # vanishes, while an elongated box keeps a large eigengap).  Conditioning
    # only on the eigengap would therefore look at the wrong stratum and could
    # report a spurious null, so every channel is conditioned on separately.
    CHANNELS = {"s_yaw": s_yaw, "s_sign": s_sign, "s_joint": s_joint}
    cov = {k: np.asarray([m[k] if k not in ("length",) else m["box_dims"][0]
                          for m in meta], dtype=float)
           for k in ("n_points", "range_m", "track_length", "length")}
    track_id = np.asarray([m["track_id"] for m in meta])
    print(f"[waymo-sensitivity] {n} observations (random sample of "
          f"{n_total_available} available) from {n_logs} logs, "
          f"{len(set(track_id.tolist()))} tracks, device={device}", flush=True)

    reference = x[int(np.argmax(s_yaw))]          # a well-conditioned reference
    roster = [
        ("no-canon", "none", YawIdentity()),
        ("yaw-hard-pca", "hard", YawPCAHard()),
        # relaxation on the eigengap channel (the textbook choice) and on the
        # sign channel (the one A1 shows real vehicles are actually near)
        ("yaw-relaxed-eigengap(t=0.05)", "relaxed",
         YawRelaxedFrame(t=0.05, channel="eigengap")),
        ("yaw-relaxed-sign(t=0.05)", "relaxed",
         YawRelaxedFrame(t=0.05, channel="sign")),
        ("yaw-relaxed-sign(t=0.2)", "relaxed",
         YawRelaxedFrame(t=0.2, channel="sign")),
        ("yaw-relaxed-joint(t=0.1)", "relaxed",
         YawRelaxedFrame(t=0.1, channel="joint")),
        ("finite-frame(K=4)", "finite", FiniteFrame(group, reference, k=4, grid_size=36)),
        ("boltzmann(eps=0.05)", "probabilistic",
         BoltzmannFrame(group, reference, eps=0.05, grid_size=36)),
        ("boltzmann(eps=0.5)", "probabilistic",
         BoltzmannFrame(group, reference, eps=0.5, grid_size=36)),
        ("group-average(K=36)", "averaging", YawGroupAveraging(36)),
    ]
    if quick:
        roster = roster[:4]

    results, per_example = {}, {"s_yaw": s_yaw, "s_sign": s_sign,
                                "s_joint": s_joint, "track_id": track_id, **cov}
    for label, family, method in roster:
        canon = as_canonical_fn(method, group)
        entry = {"family": family, "method": method.name}

        # Cost accounting (plan §3.6): probability and frame methods must never
        # be compared against a single-forward method as if their invariance
        # were free.  Recorded from the method's own output and from a measured
        # forward pass, not assumed from the constructor arguments.
        import time as _time
        from ..methods.base import samples_weights as _sw
        with torch.no_grad():
            _probe = method(x[:min(n, 256)])
        _s = _sw(_probe)
        entry["n_output_poses"] = int(_s[0].shape[1]) if _s is not None else 1
        entry["n_group_evals"] = int(
            _probe.diagnostics["n_group_evals"][0].item()
            if "n_group_evals" in _probe.diagnostics
            else entry["n_output_poses"])
        if x.is_cuda:
            torch.cuda.synchronize()
        _t0 = _time.perf_counter()
        with torch.no_grad():
            method(x[:min(n, 256)])
        if x.is_cuda:
            torch.cuda.synchronize()
        entry["forward_seconds_per_256"] = _time.perf_counter() - _t0
        entry["nan_in_output"] = _probe.nan_count()
        for r in radii:
            vals = []
            for s in range(0, n, batch):
                xb = x[s:s + batch]
                vals.append(robust_object_sensitivity(
                    canon, xb, r=r, restarts=restarts,
                    generator=gen)["per_example"].cpu().numpy())
            sens = np.concatenate(vals)
            per_example[f"sens[{label}][r={r}]"] = sens
            key = f"r={r}"
            rec = {
                "median": float(np.median(sens)),
                "p90": float(np.quantile(sens, 0.90)),
                "p95": float(np.quantile(sens, 0.95)),
                "p99": float(np.quantile(sens, 0.99)),
                "max": float(sens.max()),
                "mean": float(sens.mean()),
                "n": int(sens.size),
                "channels": {},
            }
            for cname, cvals in CHANNELS.items():
                rec["channels"][cname] = {
                    # the headline localisation statistic for this stratum
                    "spearman_with_inv_s": spearman_ci(
                        1.0 / (cvals + 1e-6), sens, n_boot=300, seed=seed,
                        groups=track_id),
                    "bins_log": conditioned_bins(cvals, sens, n_bins=10,
                                                 mode="log"),
                    "bins_quantile": conditioned_bins(cvals, sens, n_bins=10,
                                                      mode="quantile"),
                    # power law over the documented range where s is resolved
                    "powerlaw": loglog_fit(cvals, sens, n_boot=400, seed=seed),
                    # Also fit over RESTRICTED ranges (plan §20). A single global fit
                    # is the wrong model: the blow-up is confined to small s, so a
                    # full-range fit understates the exponent and fits badly. Each
                    # range carries its R^2 and its n, because near-Sigma bins hold
                    # few observations and an exponent from a handful of points must
                    # not be quoted as tight. The exponent is never forced to 1.
                    "powerlaw_by_range": {
                        f"s<{hi}": loglog_fit(cvals, sens, n_boot=400,
                                              seed=seed, fit_range=(1e-9, hi))
                        for hi in (0.3, 0.1, 0.05)},
                    # confounder control (§21)
                    "stratified_by_n_points": stratified_spearman(
                        1.0 / (cvals + 1e-6), sens, cov["n_points"], n_strata=5),
                    "stratified_by_range": stratified_spearman(
                        1.0 / (cvals + 1e-6), sens, cov["range_m"], n_strata=5),
                    "partial_all_confounders": partial_spearman(
                        1.0 / (cvals + 1e-6), sens,
                        [cov["n_points"], cov["range_m"], cov["length"]]),
                }
            entry[key] = rec
        # rigidity alongside sensitivity: low sensitivity from a collapsed frame
        # is not successful pose estimation (plan §22)
        with torch.no_grad():
            o = method(x[:min(n, 2048)])
        if o.frame is not None and o.frame.shape[-1] == o.frame.shape[-2]:
            from ..metrics import frame_rigidity
            rig = frame_rigidity(o.frame)
            entry["rigidity"] = {
                k: {"median": float(rig[k].median()),
                    "p05": float(torch.quantile(rig[k].float(), 0.05)),
                    "min": float(rig[k].min())}
                for k in ("sigma_min", "abs_det", "orthogonality_defect")}
            entry["rigidity"]["sigma_min_conditioned_s_sign"] = conditioned_bins(
                s_sign[:o.frame.shape[0]], rig["sigma_min"].cpu().numpy(),
                n_bins=8, mode="log")

        # pose-space sensitivity for deterministic pose methods
        ps = _pose_sensitivity(method, x[:min(n, 2048)], radii[len(radii) // 2],
                               restarts=restarts, generator=gen)
        if ps is not None:
            psn = ps.cpu().numpy()
            per_example[f"pose_sens[{label}]"] = psn
            entry["pose_sensitivity_deg_per_m"] = {
                "median": float(np.median(psn)), "p95": float(np.quantile(psn, 0.95)),
                "p99": float(np.quantile(psn, 0.99)), "max": float(psn.max()),
                "radius": radii[len(radii) // 2],
                "spearman_with_inv_s": {
                    c: spearman_ci(1.0 / (v[:psn.size] + 1e-6), psn, n_boot=300,
                                   seed=seed, groups=track_id[:psn.size])
                    for c, v in CHANNELS.items()},
                "bins_log_by_channel": {
                    c: conditioned_bins(v[:psn.size], psn, n_bins=10, mode="log")
                    for c, v in CHANNELS.items()},
            }
        results[label] = entry
        e0 = entry[f"r={radii[0]}"]
        print(f"  {label:24s} r={radii[0]}: p50={e0['median']:.3g} "
              f"p99={e0['p99']:.3g} "
              f"rho(s_yaw)={e0['channels']['s_yaw']['spearman_with_inv_s']['spearman']:+.3f} "
              f"rho(s_sign)={e0['channels']['s_sign']['spearman_with_inv_s']['spearman']:+.3f}",
              flush=True)

    # --- restart-convergence check (plan §22) ---------------------------
    conv = {}
    sub = x[:min(n, 512)]
    for rs in (4, 16, 64):
        v = robust_object_sensitivity(as_canonical_fn(YawPCAHard(), group), sub,
                                      r=radii[len(radii) // 2], restarts=rs,
                                      generator=gen)["per_example"].cpu().numpy()
        conv[f"restarts={rs}"] = {"median": float(np.median(v)),
                                  "p99": float(np.quantile(v, 0.99)),
                                  "max": float(v.max())}
    p99s = [conv[k]["p99"] for k in conv]
    conv["verdict"] = ("converged" if p99s[-1] < 1.2 * p99s[-2]
                       else "NOT converged: p99 still rising with restarts, so "
                            "the reported tail is a lower bound")
    results["_restart_convergence"] = conv

    np.savez_compressed(man.path("per_example", "waymo_sensitivity.npz"),
                        **{k: v for k, v in per_example.items()
                           if k != "track_id"},
                        track_id=track_id.astype("U"))
    man.save_json({"data": {"n_observations": n, "n_logs": n_logs,
                            "n_available_after_filter": n_total_available,
                            "sampling": ("uniform random across all cached logs"
                                         if n < n_total_available else "all"),
                            "n_tracks": int(len(set(track_id.tolist())))},
                   "methods": results}, "waymo_sensitivity.json")

    # --- figures --------------------------------------------------------
    r0 = radii[len(radii) // 2]
    hard = results.get("yaw-hard-pca", {}).get(f"r={r0}")
    if hard:
        for cname in ("s_yaw", "s_sign", "s_joint"):
            ch = hard["channels"][cname]
            report.plot_degeneracy_conditioned(
                ch["bins_log"],
                os.path.join(fig_dir, f"fig2_hard_pca_sensitivity_{cname}.png"),
                ylabel=f"$\\hat S_{{\\epsilon={r0}}}$ (object space)",
                title=f"Figure 2: hard yaw PCA sensitivity vs {cname}",
                fit=ch["powerlaw"])
    for cname in ("s_yaw", "s_sign"):
        modes = {}
        for label, e in results.items():
            if label.startswith("_") or f"r={r0}" not in e:
                continue
            modes[f"{label}"] = e[f"r={r0}"]["channels"][cname]["bins_log"]
        report.plot_failure_modes(
            modes, os.path.join(fig_dir, f"fig4_failure_modes_{cname}.png"),
            title=f"Sensitivity as {cname} $\\to 0$ (all families, $\\epsilon={r0}$)")

    # --- report ---------------------------------------------------------
    rows = ["| method | family | p50 | p95 | p99 | max | "
            "$\\rho(S,1/s_{yaw})$ | $\\rho(S,1/s_{sign})$ | "
            "poses | group evals | fwd s/256 |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, e in results.items():
        if label.startswith("_"):
            continue
        m = e[f"r={r0}"]
        sg = m["channels"]["s_sign"]
        sy = m["channels"]["s_yaw"]
        rows.append(
            f"| {label} | {e['family']} | {m['median']:.3g} | {m['p95']:.3g} | "
            f"{m['p99']:.3g} | {m['max']:.3g} | "
            f"{sy['spearman_with_inv_s']['spearman']:+.3f} | "
            f"{sg['spearman_with_inv_s']['spearman']:+.3f} | "
            f"{e.get('n_output_poses', 1)} | {e.get('n_group_evals', 1)} | "
            f"{e.get('forward_seconds_per_256', float('nan')):.4f} |")

    cf_rows = ["| method | channel | raw $\\rho$ | pooled within $n_{pts}$ | "
               "pooled within range | partial (all) | attenuation |",
               "|---|---|---|---|---|---|---|"]
    for label, e in results.items():
        if label.startswith("_"):
            continue
        for cname in ("s_yaw", "s_sign"):
            m = e[f"r={r0}"]["channels"][cname]
            cf_rows.append(
                f"| {label} | {cname} | "
                f"{m['spearman_with_inv_s']['spearman']:+.3f} | "
                f"{m['stratified_by_n_points']['pooled_within_strata']:+.3f} | "
                f"{m['stratified_by_range']['pooled_within_strata']:+.3f} | "
                f"{m['partial_all_confounders'].get('partial_spearman', float('nan')):+.3f} | "
                f"{m['stratified_by_n_points'].get('attenuation', float('nan')):+.2f} |")

    rig_rows = ["| method | $\\sigma_{min}$ p50 | $\\sigma_{min}$ p05 | "
                "$\\sigma_{min}$ min | $|\\det|$ p50 | $\\|A^TA-I\\|$ p50 |",
                "|---|---|---|---|---|---|"]
    for label, e in results.items():
        if label.startswith("_") or "rigidity" not in e:
            continue
        g = e["rigidity"]
        rig_rows.append(
            f"| {label} | {g['sigma_min']['median']:.4g} | "
            f"{g['sigma_min']['p05']:.4g} | {g['sigma_min']['min']:.4g} | "
            f"{g['abs_det']['median']:.4g} | "
            f"{g['orthogonality_defect']['median']:.4g} |")

    pose_rows = ["| method | pose p50 | pose p95 | pose p99 | pose max (deg/m) |",
                 "|---|---|---|---|---|"]
    for label, e in results.items():
        if label.startswith("_") or "pose_sensitivity_deg_per_m" not in e:
            continue
        p = e["pose_sensitivity_deg_per_m"]
        pose_rows.append(f"| {label} | {p['median']:.3g} | {p['p95']:.3g} | "
                         f"{p['p99']:.3g} | {p['max']:.3g} |")

    pl_rows = ["| method | channel | range | slope | CI95 | $R^2$ | n |",
               "|---|---|---|---|---|---|---|"]
    for label, e in results.items():
        if label.startswith("_") or f"r={r0}" not in e:
            continue
        for cname in ("s_yaw", "s_sign"):
            ch = e[f"r={r0}"]["channels"][cname]
            ranges = [("full", ch["powerlaw"])] + list(
                ch.get("powerlaw_by_range", {}).items())
            for rng, fit in ranges:
                ci = fit.get("ci95", [float("nan")] * 2)
                pl_rows.append(
                    f"| {label} | {cname} | {rng} | "
                    f"{fit.get('slope', float('nan')):.3f} | "
                    f"[{ci[0]:.2f}, {ci[1]:.2f}] | "
                    f"{fit.get('r2', float('nan')):.3f} | {fit.get('n', 0)} |")

    body = (
        f"{n:,} vehicle observations, {len(set(track_id.tolist())):,} tracks, "
        f"{n_logs} segments. Sensitivity radius {r0} m total-norm "
        f"(= {r0/np.sqrt(n_points)*1000:.1f} mm per-point RMS at "
        f"{n_points} points), {restarts} restarts.\n\n"
        f"All methods are measured with the **same** Dirac-embedded object-space "
        f"estimator, so hard selectors, relaxed frames and probability frames "
        f"are directly comparable. These are **empirical estimates**, never "
        f"certified suprema.\n\n"
        f"A hard yaw canonicalizer has **two** singular strata -- axis exchange "
        f"($s_{{yaw}} \\to 0$) and 180-degree sign flip (third moment $\\to 0$) "
        f"-- and A1 found the sign stratum is the nearer one for the large "
        f"majority of real vehicles. Both are therefore conditioned on "
        f"separately; conditioning only on the eigengap would examine the wrong "
        f"stratum.\n\n" + "\n".join(rows) +
        "\n\n### Confounder control (plan §21)\n\n"
        "Sparse and distant objects are both more isotropic and noisier, so a "
        "raw correlation between sensitivity and $1/s_{yaw}$ could be a sparsity "
        "artefact. If the pooled within-strata correlations collapse toward "
        "zero, the degeneracy effect is **not** established beyond sparsity.\n\n"
        + "\n".join(cf_rows) +
        "\n\n### Rigidity alongside sensitivity (plan §22)\n\n"
        "A relaxed frame can post an excellent sensitivity number simply by "
        "having collapsed. These columns make that visible: $\\sigma_{min} "
        "\\to 0$ means the frame has stopped estimating a pose.\n\n"
        + "\n".join(rig_rows) +
        "\n\n### Pose-space sensitivity\n\n"
        "For a near-symmetric object a 180-degree flip is a huge *pose* event "
        "but a small *object* change, so object-space sensitivity alone can hide "
        "a tear.\n\n" + "\n".join(pose_rows) +
        "\n\n### Power-law fits over documented ranges (§20)\n\n"
        "A single global fit is the wrong model: the blow-up is confined "
        "to small $s$. Each range is reported with its $R^2$ **and its "
        "$n$** -- near-$\\Sigma$ bins hold few observations because real "
        "vehicles rarely approach the eigengap stratum, so a good $R^2$ "
        "from a handful of points is not a tight exponent estimate. The "
        "exponent is not forced to equal one.\n\n" + "\n".join(pl_rows) +
        f"\n\n### Restart convergence (plan §22)\n\n"
        f"`{results['_restart_convergence']['verdict']}`\n\n"
        f"```json\n{ {k: v for k, v in results['_restart_convergence'].items() if k != 'verdict'} }\n```")
    report.write_markdown(man.path("REPORT.md"),
                          "Experiment A2 - Waymo degeneracy-conditioned sensitivity",
                          [("Results", body)])
    man.write()
    print(f"[waymo-sensitivity] wrote {man.dir}")
    return man.dir
