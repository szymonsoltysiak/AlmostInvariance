"""Main-paper figures (plan §23, §24, §25).

Built only from stored run outputs, so a plotting change costs seconds rather
than GPU hours, and every panel traces to a run directory recorded in the
artifact manifest.

Three deliverables:

* **§24 Waymo** -- one multi-panel figure carrying most of the empirical story:
  vehicle-vs-pedestrian population, tearing localisation, the relaxation
  mechanism, and the downstream cost.
* **§25 molecular** -- SPICE-vs-MD17 population, force sensitivity against
  degeneracy, force sensitivity against canonicalizer sensitivity, and the
  sensitivity tail by method family.
* **§23 Pareto** -- four panels, with object-space and pose-space stability
  kept distinct.  Never described as a theoretical bound.
"""
from __future__ import annotations

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .. import report  # noqa: E402
from .paper_artifacts import latest_runs  # noqa: E402

FRONTIER_CAPTION = ("empirical constrained frontier over evaluated "
                    "configurations (not a theoretical lower bound)")


def _load(p):
    with open(p) as f:
        return json.load(f)


def _npz(run_dir):
    out = {}
    for f in glob.glob(os.path.join(run_dir, "per_example", "*.npz")):
        z = np.load(f, allow_pickle=False)
        for k in z.files:
            out.setdefault(k, z[k])
    return out


def _ecdf(ax, vals, label, **kw):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    if v.size == 0:
        return
    v = np.sort(v)
    ax.plot(v, np.arange(1, v.size + 1) / v.size, label=f"{label} (n={v.size:,})",
            **kw)


def waymo_main(runs, out_path):
    """§24: the one figure that carries most of the Waymo story."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # -- Panel A: population, vehicles vs pedestrians ---------------------
    ax = axes[0][0]
    drew = False
    for key, lab, sty in (("waymo_population", "vehicles", "-"),
                          ("waymo_population_pedestrian", "pedestrians", "--")):
        if key not in runs:
            continue
        z = _npz(runs[key]["dir"])
        for score, cname, col in (("s_yaw", "eigengap", "tab:blue"),
                                  ("s_sign", "sign rule", "tab:red")):
            if score in z:
                _ecdf(ax, z[score], f"{lab}: {cname}", ls=sty, color=col)
                drew = True
    if drew:
        ax.set_xscale("log")
        ax.set_yscale("log")
        for t in (0.02, 0.05):
            ax.axvline(t, color="k", ls=":", alpha=0.4)
        ax.legend(fontsize=7)
    ax.set_xlabel("degeneracy score $s$")
    ax.set_ylabel("$P(s < t)$")
    ax.set_title("A. Which stratum each class populates", fontsize=10)
    ax.grid(alpha=0.3, which="both")

    # -- Panel B: tearing localisation ------------------------------------
    # The quantity §24 asks for is the EXCEEDANCE RATE per degeneracy bin, not a
    # quantile of the increment: with ~10-30% of steps exceeding 90 degrees the
    # p90 of the increment saturates near 180 and is not discriminative.
    # Computed directly from the stored per-step arrays.
    ax = axes[0][1]
    for key, lab, mk in (("waymo_temporal", "vehicles", "o-"),
                         ("waymo_temporal_pedestrian", "pedestrians", "s--")):
        if key not in runs:
            continue
        z = _npz(runs[key]["dir"])
        dk = next((k for k in z if k.endswith("|delta_deg")
                   and "hard-pca" in k), None)
        if dk is None:
            continue
        delta = np.asarray(z[dk], dtype=float)
        for cname, col in (("s_sign", "tab:red"), ("s_yaw", "tab:blue")):
            sk = next((k for k in z if k.endswith(f"|{cname}")
                       and "hard-pca" in k), None)
            if sk is None:
                continue
            sc = np.asarray(z[sk], dtype=float)
            m = np.isfinite(delta) & np.isfinite(sc) & (sc > 0)
            if m.sum() < 100:
                continue
            d, c = delta[m], sc[m]
            edges = np.unique(np.quantile(c, np.linspace(0, 1, 9)))
            xs, ys = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                sel = (c >= lo) & (c <= hi)
                if sel.sum() < 30:
                    continue
                xs.append(float(np.median(c[sel])))
                ys.append(float((d[sel] > 90).mean()))
            if xs:
                ax.plot(xs, ys, mk, color=col, ms=4, lw=1.2,
                        label=f"{lab}: {cname}")
    ax.set_xscale("log")
    ax.set_xlabel("degeneracy score $s$ (bin median)")
    ax.set_ylabel("$P(|\\Delta_{pose}| > 90^\\circ)$")
    ax.set_title("B. Temporal tearing vs degeneracy", fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, which="both")

    # -- Panel C: the relaxation mechanism --------------------------------
    ax = axes[1][0]
    if "waymo_sensitivity" in runs:
        r = _load(runs["waymo_sensitivity"]["results"])
        names, raw, proj, coll = [], [], [], []
        for k, v in r.get("methods", {}).items():
            f = v.get("frame_vs_projected_pose")
            if not f:
                continue
            names.append(k.replace("yaw-", ""))
            raw.append(f["raw_frame_p99"])
            proj.append(f["projected_pose_p99"])
            coll.append(f["frac_collapsed_sigma_min_below_0.1"])
        if names:
            xi = np.arange(len(names))
            ax.bar(xi - 0.2, raw, 0.4, label="raw frame $S$ p99")
            ax.bar(xi + 0.2, proj, 0.4, label="projected pose $S$ p99")
            ax.set_yscale("log")
            ax.set_xticks(xi)
            ax.set_xticklabels(names, rotation=25, ha="right", fontsize=6)
            for i, c in enumerate(coll):
                ax.annotate(f"{100*c:.0f}% collapsed", (i, max(proj) * 0.6),
                            fontsize=5, ha="center", rotation=90)
            ax.legend(fontsize=7)
    ax.set_ylabel("sensitivity p99")
    ax.set_title("C. Relaxation: continuity bought with collapse", fontsize=10)
    ax.grid(alpha=0.3, axis="y", which="both")

    # -- Panel D: downstream cost -----------------------------------------
    ax = axes[1][1]
    if "waymo_retrieval" in runs:
        r = _load(runs["waymo_retrieval"]["results"])
        ms = {k: v for k, v in r.get("methods", {}).items()
              if not k.startswith("_") and "error" not in v}
        want = ["no-canon", "hard-pca", "relaxed-sign(t=0.05)",
                "relaxed-sign(t=0.3)", "group-avg=12", "coord-group-avg",
                "invariant"]
        sel = [k for k in want if k in ms] or list(ms)
        near = [ms[k]["recall1_near_sigma_sign"] for k in sel]
        far = [ms[k]["recall1_far_sigma_sign"] for k in sel]
        xi = np.arange(len(sel))
        ax.bar(xi - 0.2, far, 0.4, label="far from $\\Sigma$")
        ax.bar(xi + 0.2, near, 0.4, label="near $\\Sigma$ (sign)")
        ax.set_xticks(xi)
        ax.set_xticklabels(sel, rotation=25, ha="right", fontsize=6)
        ax.legend(fontsize=7)
    ax.set_ylabel("Recall@1")
    ax.set_title("D. Downstream cost, by distance to $\\Sigma$", fontsize=10)
    ax.grid(alpha=0.3, axis="y")

    fig.suptitle("Waymo: population, tearing, mechanism, consequence", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def molecular_main(runs, out_path):
    """§25: the molecular figure."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax = axes[0][0]
    if "spice_population" in runs:
        z = _npz(runs["spice_population"]["dir"])
        for k, lab in (("s_pca", "SPICE $s_{PCA}$"), ("s_12", "SPICE $s_{12}$"),
                       ("s_23", "SPICE $s_{23}$"),
                       ("orientation", "SPICE orientation")):
            if k in z:
                _ecdf(ax, z[k], lab)
        r = _load(runs["spice_population"]["results"])
        md = (r.get("md17_aspirin") or {}).get("quantiles")
        if md:
            ax.axvline(min(md.values()), color="k", ls="--",
                       label=f"MD17 aspirin minimum ({min(md.values()):.3f})")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.legend(fontsize=7)
    ax.set_xlabel("degeneracy score")
    ax.set_ylabel("$P(s<t)$")
    ax.set_title("A. SPICE vs MD17 singular mass", fontsize=10)
    ax.grid(alpha=0.3, which="both")

    if "spice_energy_force" in runs:
        r = _load(runs["spice_energy_force"]["results"])
        ms = {k: v for k, v in r.get("methods", {}).items() if "error" not in v}
        fk = sorted({x for v in ms.values() for x in v
                     if x.startswith("force_sensitivity[")})
        k0 = fk[-1] if fk else None

        ax = axes[0][1]
        for k, v in ms.items():
            b = (v.get(k0) or {}).get("bins_log_s_pca", {}).get("bins")
            if not b:
                continue
            ax.plot([q["center"] for q in b], [q.get("q0.99") for q in b],
                    "o-", ms=3, label=k, lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("$s_{PCA}$")
        ax.set_ylabel("force sensitivity p99")
        ax.set_title("B. Force sensitivity vs $s_{PCA}$", fontsize=10)
        ax.legend(fontsize=5, ncol=2)
        ax.grid(alpha=0.3, which="both")

        ax = axes[1][0]
        for k, v in ms.items():
            blk = v.get("canon_sensitivity_vs_force_sensitivity")
            b = (blk or {}).get("bins_force_vs_canon", {}).get("bins")
            if not b:
                continue
            ax.plot([q["center"] for q in b], [q.get("q0.5") for q in b],
                    "o-", ms=3, label=k, lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("canonicalizer local sensitivity")
        ax.set_ylabel("force sensitivity (median)")
        ax.set_title("C. Force sensitivity vs canonicalizer sensitivity",
                     fontsize=10)
        ax.legend(fontsize=5, ncol=2)
        ax.grid(alpha=0.3, which="both")

        ax = axes[1][1]
        fam = {"raw": "none", "augment": "augmentation",
               "invariant": "architectural", "group-avg=k=8": "averaging"}
        names, vals, cols = [], [], []
        cmap = {"none": "tab:gray", "augmentation": "tab:gray",
                "architectural": "tab:green", "averaging": "tab:blue"}
        for k, v in ms.items():
            p99 = (v.get(k0) or {}).get("p99")
            if p99 is None:
                continue
            names.append(k)
            vals.append(p99)
            cols.append(cmap.get(fam.get(k, "canonicalization"), "tab:red"))
        if names:
            order = np.argsort(vals)
            ax.barh([names[i] for i in order], [vals[i] for i in order],
                    color=[cols[i] for i in order])
            ax.set_xscale("log")
            ax.tick_params(axis="y", labelsize=6)
        ax.set_xlabel("force sensitivity p99")
        ax.set_title("D. Sensitivity tail by method family\n"
                     "(red = canonicalization-based)", fontsize=9)
        ax.grid(alpha=0.3, axis="x", which="both")

    fig.suptitle("Molecular: population, force sensitivity, attribution",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _pose_vs_object_panel(pts, out_path):
    """Object-space against pose-space sensitivity, log-log, with a y=x line.

    This is deliberately NOT drawn as a Pareto frontier.  Both axes are
    "lower is better", so no trade-off curve exists to trace; the figure exists
    to show that the two quantities disagree.  A point far above the diagonal
    is a method that looks stable when the object is measured and is not stable
    when the pose is.
    """
    sub = [p for p in pts if np.isfinite(p.get("object_sens_p99", np.nan))
           and p.get("pose_stability") is not None
           and np.isfinite(p.get("pose_stability", np.nan))]
    if len(sub) < 2:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    xs = np.array([p["object_sens_p99"] for p in sub])
    ys = np.array([-p["pose_stability"] for p in sub])
    lo = min(xs.min(), ys.min()) * 0.6
    hi = max(xs.max(), ys.max()) * 2.4  # headroom for the top label
    ax.plot([lo, hi], [lo, hi], ls="--", lw=1, color="0.5",
            label="equal sensitivity (y = x)")
    fams = sorted({p.get("family", "?") for p in sub})
    cmap = plt.get_cmap("tab10")
    for i, fam in enumerate(fams):
        f = [p for p in sub if p.get("family", "?") == fam]
        ax.scatter([p["object_sens_p99"] for p in f],
                   [-p["pose_stability"] for p in f],
                   s=70, color=cmap(i % 10), edgecolor="k", lw=0.5,
                   zorder=3, label=fam)
    # Alternate the label offsets so near-coincident points stay readable.
    for j, p in enumerate(sorted(sub, key=lambda q: q["object_sens_p99"])):
        dy = 1.35 if j % 2 == 0 else 0.62
        ax.annotate(p["label"], (p["object_sens_p99"],
                                 -p["pose_stability"] * dy),
                    fontsize=6.5, ha="center",
                    va="bottom" if j % 2 == 0 else "top")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("object-space sensitivity p99 (lower better)")
    ax.set_ylabel("pose-space sensitivity p99 (lower better)")
    ax.set_title("Object-space stability does not capture pose-space "
                 f"stability (n = {len(sub)})", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def object_vs_pose(runs, out_path, out_root="runs"):
    """The side-by-side figure: object-space and pose-space against degeneracy.

    Both curves are drawn on the SAME axes for each channel, which is the whole
    point: object-space sensitivity can sit near its no-op floor while the
    selected pose swings by up to 180 degrees, because the two configurations a
    selector exchanges near a symmetry are themselves nearly identical. A
    per-panel private y-scale would hide exactly the discrepancy the figure
    exists to show, so one shared log scale is used throughout.
    """
    from . import sections as SEC

    classes, data = [], {}
    for cls in ("vehicle", "pedestrian"):
        run = SEC._newest(out_root, *SEC.CLASS_RUNS[cls]["sensitivity"])
        if not run:
            continue
        h = run["results"].get("methods", {}).get("yaw-hard-pca", {})
        rk = SEC._radius_key(h)
        if not rk:
            continue
        classes.append(cls)
        data[cls] = (h, rk)
    if not classes:
        return None

    chans = ("s_yaw", "s_sign", "s_joint")
    labels = {"s_yaw": "eigengap  $s_{yaw}$",
              "s_sign": "orientation/sign  $s_{sign}$",
              "s_joint": "joint  $s_{joint}$"}

    def curve(node, ch):
        b = (node or {}).get("channels", {}).get(ch, {}).get("bins_log", {})
        pts = [(e["center"], e.get("q0.99")) for e in b.get("bins", [])
               if e.get("n", 0) > 0 and e.get("q0.99") is not None]
        pts.sort()
        return ([p[0] for p in pts], [p[1] for p in pts])

    # One shared y range so the two spaces are visually comparable.
    allv = []
    for cls in classes:
        h, rk = data[cls]
        for ch in chans:
            for node in (h.get(rk), h.get(f"pose_sensitivity[{rk}]")):
                allv += [v for v in curve(node, ch)[1] if v and v > 0]
    if not allv:
        return None
    ylo, yhi = min(allv) * 0.6, max(allv) * 2.5

    fig, axes = plt.subplots(len(classes), len(chans),
                             figsize=(4.1 * len(chans), 3.5 * len(classes)),
                             squeeze=False)
    for i, cls in enumerate(classes):
        h, rk = data[cls]
        for j, ch in enumerate(chans):
            ax = axes[i][j]
            ox, oy = curve(h.get(rk), ch)
            px, py = curve(h.get(f"pose_sensitivity[{rk}]"), ch)
            if ox:
                ax.plot(ox, oy, "o-", color="tab:blue", ms=4, lw=1.6,
                        label="object space")
            if px:
                ax.plot(px, py, "s--", color="tab:red", ms=4, lw=1.6,
                        label="pose space")
            # Pose sensitivity is an angle divided by a radius, so it cannot
            # exceed 180/r.  Several curves sit exactly on that ceiling,
            # meaning the pose has flipped as far as it can and differences
            # up there are censored rather than genuinely small.  Draw it.
            ceil = 180.0 / float(rk[2:])
            ax.axhline(ceil, color="0.25", ls=(0, (4, 2)), lw=1.1, zorder=6)
            ax.text(0.02, ceil * 1.12, f"$180^\\circ/r$ = {ceil:.0f}",
                    transform=ax.get_yaxis_transform(), ha="left",
                    va="bottom", fontsize=6, color="0.25", zorder=7)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(ylo, yhi)
            ax.grid(alpha=0.3, which="both")
            # tail ratios, so the eye and the number agree
            def _tr(node):
                return (node or {}).get("channels", {}).get(ch, {}).get(
                    "tail_ratio_p99", {}).get("ratio")
            to, tp = _tr(h.get(rk)), _tr(h.get(f"pose_sensitivity[{rk}]"))
            bits = []
            if to is not None:
                bits.append(f"object {to:.1f}x")
            if tp is not None:
                bits.append(f"pose {tp:.1f}x")
            if bits:
                ax.set_title(f"{cls}s -- {labels[ch]}\ntail ratio: "
                             + ", ".join(bits), fontsize=8)
            else:
                ax.set_title(f"{cls}s -- {labels[ch]}", fontsize=8)
            if j == 0:
                ax.set_ylabel("sensitivity p99 in bin")
            if i == len(classes) - 1:
                ax.set_xlabel("degeneracy score $s$ (bin centre)")
            if i == 0 and j == 0:
                ax.legend(fontsize=7, loc="lower left")
    fig.suptitle("Object- and pose-space sensitivity disagree: the selected "
                 "pose swings further, and localises differently\n"
                 f"hard PCA, same perturbations, "
                 f"{data[classes[0]][1].replace('r=', 'r = ')}, shared log "
                 "scale; dotted line is the $180^\\circ/r$ ceiling on pose "
                 "sensitivity", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def pareto(runs, out_dir):
    """§23: Pareto panels, object- and pose-space stability kept distinct."""
    made = []
    if "waymo_sensitivity" not in runs:
        return made
    r = _load(runs["waymo_sensitivity"]["results"])
    ms = {k: v for k, v in r.get("methods", {}).items() if not k.startswith("_")}
    # Pin every panel to ONE named radius.  The previous code took whichever
    # "r=" key came first, which is the *smallest* radius, while the pose-space
    # measurement is recorded at the middle one -- so the axes of a single plot
    # could describe perturbations of different sizes.  The middle radius is
    # chosen because that is where the runner computes frame-versus-projected
    # pose, and it is named in the axis labels so the reader can see it.
    radii = sorted({k for v in ms.values() for k in v if k.startswith("r=")},
                   key=lambda k: float(k[2:]))
    if not radii:
        return made
    rk = radii[len(radii) // 2]
    rlab = rk.replace("r=", "r = ")
    task = {}
    if "waymo_retrieval" in runs:
        rr = _load(runs["waymo_retrieval"]["results"])
        for k, v in rr.get("methods", {}).items():
            if isinstance(v, dict) and "recall1" in v:
                task[k] = v["recall1"]

    pts = []
    for k, v in ms.items():
        if rk not in v:
            continue
        # Pose-space stability is only defined for a method that returns a
        # single rigid pose: a set-valued or distributional method has no one
        # pose to perturb, and no-canon has none at all.  Those methods are
        # absent from panel D by construction rather than by omission.
        pk = f"pose_sensitivity[{rk}]" if f"pose_sensitivity[{rk}]" in v else None
        pose_p99 = v[pk]["p99"] if pk else (
            v.get("frame_vs_projected_pose", {}).get("projected_pose_p99"))
        fam = v.get("family", "?")
        # The retrieval roster and the sensitivity roster are not identical --
        # retrieval trains a model per arm, so it evaluates fewer -- and the
        # names are matched by substring.  Record WHICH arm each row was paired
        # with, so a wrong pairing is visible in the CSV instead of silently
        # moving a point on the plot.  Arms with no counterpart stay NaN and are
        # simply absent from the task panel.
        def _norm(x):
            return x.replace("yaw-", "").replace("-", "")
        match = next((tk for tk in task
                      if _norm(tk) in _norm(k) or _norm(k) in _norm(tk)), None)
        t = task[match] if match else float("nan")
        pts.append({
            "family": fam, "label": k.replace("yaw-", ""),
            "object_stability": -v[rk]["p99"],
            "pose_stability": (-pose_p99 if pose_p99 is not None
                               else float("nan")),
            "object_sens_p99": v[rk]["p99"],
            "invariance_proxy": v[rk]["channels"]["s_sign"]
                .get("tail_ratio_p99", {}).get("ratio", float("nan")),
            "compute": max(v.get("n_group_evals", 1), 1),
            "task": t,
            "task_matched_to": match or "",
            "rigidity": v.get("rigidity", {}).get("sigma_min", {}).get("p05",
                                                                      float("nan")),
        })
    specs = [
        ("object_sens_p99", "rigidity",
         f"object-space sensitivity p99 at {rlab} (lower better)",
         "frame rigidity $\\sigma_{min}$ p05 (higher better)",
         "paretoA_stability_vs_rigidity.png"),
        ("object_sens_p99", "task",
         f"object-space sensitivity p99 at {rlab} (lower better)",
         "retrieval Recall@1 (higher better)",
         "paretoB_stability_vs_task.png"),
        ("compute", "object_stability",
         "group evaluations per forward (cost)",
         f"object-space stability at {rlab} ($-$p99, higher better)",
         "paretoC_compute_vs_stability.png"),
    ]
    for xk, yk, xl, yl, fname in specs:
        sub = [p for p in pts if np.isfinite(p.get(xk, np.nan))
               and np.isfinite(p.get(yk, np.nan))]
        if len(sub) < 2:
            continue
        # State how many configurations the panel actually rests on.  Panels
        # differ: the task axis exists only for arms the retrieval experiment
        # also trained, so a frontier drawn over three points must not read as
        # authoritatively as one drawn over ten.
        p = report.plot_pareto_families(
            sub, os.path.join(out_dir, fname), x_key=xk, y_key=yk,
            x_label=xl, y_label=yl,
            title=f"Figure: {FRONTIER_CAPTION} (n = {len(sub)})")
        if p:
            made.append(os.path.basename(p))
    d = _pose_vs_object_panel(
        pts, os.path.join(out_dir, "paretoD_object_vs_pose_stability.png"))
    if d:
        made.append(os.path.basename(d))
    report.write_csv(pts, os.path.join(out_dir, "pareto_points.csv"))
    return made


def build(out_root="runs", main_dir="artifacts/iclr_main",
          appendix_dir="artifacts/iclr_appendix"):
    os.makedirs(main_dir, exist_ok=True)
    os.makedirs(appendix_dir, exist_ok=True)
    runs = latest_runs(out_root)
    made = {"main": [], "appendix": []}
    p = waymo_main(runs, os.path.join(main_dir, "fig_waymo_main.png"))
    made["main"].append(os.path.basename(p))
    p = molecular_main(runs, os.path.join(main_dir, "fig_molecular_main.png"))
    made["main"].append(os.path.basename(p))
    p = object_vs_pose(runs, os.path.join(main_dir, "fig_object_vs_pose.png"),
                       out_root=out_root)
    if p:
        made["main"].append(os.path.basename(p))
    made["appendix"] += pareto(runs, appendix_dir)
    with open(os.path.join(main_dir, "figure_manifest.json"), "w") as f:
        json.dump({"figures": made,
                   "sources": {k: v["dir"] for k, v in runs.items()},
                   "frontier_caption": FRONTIER_CAPTION}, f, indent=2)
    print(f"[final-figures] main: {made['main']}")
    print(f"[final-figures] appendix: {made['appendix']}")
    return made


def run(*, seed=0, device=None, out_root="runs", quick=False, final=False,
        allow_dirty=False, main_dir="artifacts/iclr_main",
        appendix_dir="artifacts/iclr_appendix"):
    return build(out_root=out_root, main_dir=main_dir, appendix_dir=appendix_dir)
