"""Five paper figures, all recomputed from stored run outputs.

No training and no data reloading: every panel is drawn from a run's JSON or
its stored per-example arrays.  Each figure records in its own caption which
run it came from, so a figure in the manuscript can be traced the same way a
table can.
"""
from __future__ import annotations

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CEIL_NOTE = "dashed line: $180^\\circ/r$ ceiling on pose sensitivity"


def _load(p):
    with open(p) as f:
        return json.load(f)


def _newest(out_root, pat, fname):
    c = [d for d in sorted(glob.glob(os.path.join(out_root, pat)))
         if os.path.exists(os.path.join(d, fname))]
    if not c:
        return None
    return {"dir": c[-1], "results": _load(os.path.join(c[-1], fname))}


def _all_seeds(out_root, pat, fname):
    """Every completed final run keyed by seed."""
    out = {}
    for d in sorted(glob.glob(os.path.join(out_root, pat))):
        rp, mp = os.path.join(d, fname), os.path.join(d, "manifest.json")
        if not (os.path.exists(rp) and os.path.exists(mp)):
            continue
        m = _load(mp)
        if m.get("final") and m.get("seed") is not None:
            out[int(m["seed"])] = _load(rp)
    return out


def _npz(run_dir, name):
    p = os.path.join(run_dir, "per_example", name)
    return np.load(p, allow_pickle=True) if os.path.exists(p) else None


def _sweep(entries, xkey="threshold", ykey="fraction_below"):
    pts = sorted((e[xkey], e[ykey]) for e in entries
                 if e.get(xkey) is not None and e.get(ykey) is not None)
    return [p[0] for p in pts], [p[1] for p in pts]


# ======================================================================
# 5. Which singular strata the data actually populate
# ======================================================================
def active_strata(out_root, path):
    """Population mass near each candidate stratum, four domains.

    The panels deliberately do not share an x axis: the scores are different
    dimensionless quantities on different groups, and forcing one axis would
    imply a comparability that does not exist.  What is comparable is the
    *shape* -- how fast mass accumulates as the stratum is approached.
    """
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 3.9))
    src = []

    # (a) Waymo eigengap, both classes; (b) Waymo sign, both classes
    for ax, key, title in ((axes[0], "threshold_sweep_s_yaw",
                            "Waymo: eigenvalue collision $s_{yaw}$"),
                           (axes[1], "threshold_sweep_s_sign",
                            "Waymo: orientation/sign $s_{sign}$")):
        for cls, style in (("vehicle", "o-"), ("pedestrian", "s--")):
            r = _newest(out_root, f"waymo-population-{cls}-*",
                        "waymo_population.json")
            if not r:
                continue
            x, y = _sweep(r["results"].get(key, []))
            if x:
                ax.plot(x, y, style, ms=4, lw=1.6, label=f"{cls}s")
                src.append(os.path.basename(r["dir"]))
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("threshold $t$")
        ax.legend(fontsize=7)

    # (c) SPICE against MD17
    r = _newest(out_root, "spice-population-*", "spice_population.json")
    ax = axes[2]
    if r:
        res = r["results"]
        x, y = _sweep(res.get("threshold_sweep_s_pca_population_weighted")
                      or res.get("threshold_sweep_s_pca", []))
        if x:
            ax.plot(x, y, "o-", ms=4, lw=1.6, label="SPICE (polyatomic)")
        cmp_ = res.get("md17_vs_spice", {})
        pts = sorted((float(k.split("_below_")[1]), v)
                     for k, v in cmp_.items()
                     if k.startswith("md17_frac_below_"))
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "s--", ms=5,
                    lw=1.6, color="tab:red", label="MD17 aspirin")
            if all(p[1] == 0 for p in pts):
                ax.annotate("exactly zero at every\nthreshold tested",
                            xy=(pts[len(pts) // 2][0], 0), xytext=(0.3, 0.25),
                            textcoords="axes fraction", fontsize=6.5,
                            color="tab:red",
                            arrowprops=dict(arrowstyle="->", lw=0.8,
                                            color="tab:red"))
        src.append(os.path.basename(r["dir"]))
    ax.set_title("Molecules: PCA gap $s_{PCA}$", fontsize=9)
    ax.set_xlabel("threshold $t$")
    ax.legend(fontsize=7)

    # (d) JetClass sorting ties
    r = _newest(out_root, "jetclass-*", "jetclass.json")
    ax = axes[3]
    if r:
        x, y = _sweep(r["results"].get("degeneracy", {})
                      .get("gap_threshold_sweep", []))
        if x:
            ax.plot(x, y, "o-", ms=4, lw=1.6, color="tab:green",
                    label="JetClass jets")
            src.append(os.path.basename(r["dir"]))
    ax.set_title("Sets: normalised adjacent $p_T$ gap", fontsize=9)
    ax.set_xlabel("threshold $t$")
    ax.legend(fontsize=7)

    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
        ax.set_ylim(1e-5, 1.5)
    axes[0].set_ylabel("$P(s < t)$")
    fig.suptitle("The same obstruction, very different occupancy: how much "
                 "probability mass each dataset places near its own "
                 "canonicalization stratum\\n"
                 "axes are not shared -- the scores are different "
                 "dimensionless quantities on different group actions",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ======================================================================
# 6. Natural temporal tearing
# ======================================================================
def temporal_tearing(out_root, path, cls="vehicle"):
    """A refined tear in context, with the controls beside it."""
    run = _newest(out_root, f"waymo-temporal-{cls}-*", "waymo_temporal.json")
    if not run:
        return None
    res = run["results"]
    z = _npz(run["dir"], "waymo_temporal_steps.npz")
    if z is None:
        return None
    tests = res.get("refinement_tests", [])
    jumps = [t for t in tests if t.get("verdict") == "jump"]
    if not (jumps and "track_id" in z.files):
        return None

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.4))
    hard = "yaw-hard-pca"
    tid = z["track_id"]

    # (a) refinement: a jump plateaus, a smooth event decays
    ax = axes[0][0]
    for t, style, lab in ((jumps[0], "o-", "classified jump"),
                          (next((x for x in tests
                                 if x.get("verdict") == "smooth"), None),
                           "s--", "classified smooth")):
        if not t:
            continue
        pr = t.get("per_resolution", [])
        ax.plot([p["resolution"] for p in pr],
                [p["max_adjacent_change"] for p in pr], style, ms=4, lw=1.6,
                label=f"{lab}: retains "
                      f"{100.0 * t.get('shrink_ratio', float('nan')):.0f}% of "
                      f"its coarsest value")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("interpolation resolution")
    ax.set_ylabel("max adjacent pose change (deg)")
    ax.set_title("(a) Refinement test: a tear does not shrink when the path "
                 "is refined", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    # (b) one representative track: pose increment against degeneracy
    ev = jumps[0]
    sel = tid == ev["track"]
    ax = axes[0][1]
    if sel.sum() > 3:
        d = z[f"{hard}|delta_deg"][sel]
        ss = z[f"{hard}|s_sign"][sel]
        gt = z[f"{hard}|gt_heading_delta_deg"][sel]
        step = np.arange(d.size)
        ax.plot(step, d, "-", lw=1.4, color="tab:red",
                label="|$\\Delta$ canonical pose|")
        ax.plot(step, np.abs(gt), "-", lw=1.0, color="0.5",
                label="|$\\Delta$ annotated heading| (control)")
        ax.axhline(90, ls=":", lw=1, color="k")
        ax.set_ylabel("degrees")
        ax.set_xlabel("step along track")
        ax2 = ax.twinx()
        ax2.plot(step, ss, "-", lw=1.2, color="tab:blue", alpha=0.8)
        ax2.set_yscale("log")
        ax2.set_ylabel("$s_{sign}$", color="tab:blue")
        ax2.tick_params(axis="y", labelcolor="tab:blue")
        # Whether THIS track shows the population localisation is a fact to
        # check, not to assert: it is selected for having a refined tear, not
        # for illustrating the distributional trend, and it need not agree
        # with it.
        fl = d > 90.0
        agree = (fl.any() and (~fl).any()
                 and float(np.median(ss[fl])) < float(np.median(ss[~fl])))
        ax.set_title(
            f"(b) One track ({ev['track'][:8]}), selected for the largest "
            f"refined tear:\npose increments and $s_{{sign}}$, with the "
            f"annotated-heading control"
            + ("" if agree else "  [per-track $s_{sign}$ runs counter to the "
                                "population trend]"), fontsize=8.5)
        ax.legend(fontsize=6.5, loc="upper left")
        ax.grid(alpha=0.3)

    # (c) relaxed-frame rigidity along the same track
    ax = axes[1][0]
    drew = False
    for meth, col in (("yaw-relaxed-sign(t=0.05)", "tab:orange"),
                      ("yaw-relaxed-eigengap(t=0.05)", "tab:green")):
        k = f"{meth}|sigma_min"
        if k in z.files and sel.sum() > 3:
            ax.plot(np.arange(sel.sum()), z[k][sel], "-", lw=1.3, color=col,
                    label=meth.replace("yaw-", ""))
            drew = True
    if drew:
        ax.axhline(0.1, ls=":", lw=1, color="k")
        ax.text(0.01, 0.11, "collapse cutoff 0.1", fontsize=6,
                transform=ax.get_yaxis_transform())
        ax.set_ylabel("$\\sigma_{min}$ of the relaxed frame")
        ax.set_xlabel("step along track")
        ax.set_title("(c) Relaxed frames lose rigidity on the same steps",
                     fontsize=9)
        ax.legend(fontsize=6.5)
        ax.grid(alpha=0.3)

    # (d) near/far exceedance rates, both classes, all channels
    ax = axes[1][1]
    labels, near, far = [], [], []
    for c in ("vehicle", "pedestrian"):
        r2 = _newest(out_root, f"waymo-temporal-{c}-*", "waymo_temporal.json")
        if not r2:
            continue
        ci = r2["results"].get(hard, {}).get("clustered_intervals", {})
        for ch in ("s_yaw", "s_sign", "s_joint"):
            b = ci.get(ch, {})
            if not b.get("risk_ratio"):
                continue
            labels.append(f"{c[:3]}\n{ch}")
            near.append(b["P(>90)|near"]["mean"])
            far.append(b["P(>90)|far"]["mean"])
    if labels:
        xi = np.arange(len(labels))
        ax.bar(xi - 0.19, near, 0.38, label="near $\\Sigma$", color="tab:red")
        ax.bar(xi + 0.19, far, 0.38, label="far from $\\Sigma$",
               color="tab:blue")
        ax.set_xticks(xi)
        ax.set_xticklabels(labels, fontsize=6.5)
        ax.set_ylabel("$P(|\\Delta \\mathrm{pose}| > 90^\\circ)$")
        ax.set_title("(d) Tearing is localised, and the baseline differs by "
                     "class", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3, axis="y")

    fig.suptitle(
        f"Natural temporal tearing on real tracks "
        f"({os.path.basename(run['dir'])})\n"
        f"panels (b) and (c) are ONE track chosen for the largest refined "
        f"tear, shown for mechanism; the localisation claim is distributional "
        f"and lives in panel (d)", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ======================================================================
# 7. Object versus pose space, on the paired intersection
# ======================================================================
def object_vs_pose_paired(out_root, path, radius="r=0.2"):
    """Object- and pose-space sensitivity on identical examples.

    Built from the stored per-example arrays rather than the binned summaries,
    so both spaces use the same examples and the same bins.  The earlier
    version of this figure read the two spaces from summaries computed over
    different sample sizes, which invited the objection that the comparison was
    unpaired.
    """
    chans = ("s_yaw", "s_sign", "s_joint")
    labels = {"s_yaw": "eigengap $s_{yaw}$",
              "s_sign": "orientation/sign $s_{sign}$",
              "s_joint": "joint $s_{joint}$"}
    data = {}
    for cls in ("vehicle", "pedestrian"):
        run = _newest(out_root, f"waymo-sensitivity-{cls}-*",
                      "waymo_sensitivity.json")
        if not run:
            continue
        z = _npz(run["dir"], "waymo_sensitivity.npz")
        if z is None:
            continue
        ok, pk = (f"sens[yaw-hard-pca][{radius}]",
                  f"pose_sens[yaw-hard-pca][{radius}]")
        if ok not in z.files or pk not in z.files:
            continue
        pose = z[pk]
        n = pose.size
        data[cls] = {"obj": z[ok][:n], "pose": pose, "n": n,
                     "scores": {c: z[c][:n] for c in chans if c in z.files},
                     "run": os.path.basename(run["dir"])}
    if not data:
        return None

    r = float(radius[2:])
    ceil = 180.0 / r
    classes = list(data)
    fig, axes = plt.subplots(len(classes), len(chans),
                             figsize=(4.2 * len(chans), 3.6 * len(classes)),
                             squeeze=False)
    lo = min(min(d["obj"].min(), d["pose"].min()) for d in data.values())
    lo = max(lo, 1e-3) * 0.6
    hi = ceil * 3.0
    for i, cls in enumerate(classes):
        d = data[cls]
        for j, ch in enumerate(chans):
            ax = axes[i][j]
            sc = d["scores"].get(ch)
            if sc is None:
                continue
            # equal-count quantile bins on the SAME examples
            edges = np.quantile(sc, np.linspace(0, 1, 11))
            edges[-1] *= 1.000001
            cen, o99, p99, nb = [], [], [], []
            for a, b in zip(edges[:-1], edges[1:]):
                m = (sc >= a) & (sc < b)
                if m.sum() < 10:
                    continue
                cen.append(float(np.median(sc[m])))
                o99.append(float(np.quantile(d["obj"][m], 0.99)))
                p99.append(float(np.quantile(d["pose"][m], 0.99)))
                nb.append(int(m.sum()))
            if not cen:
                continue
            ax.plot(cen, o99, "o-", color="tab:blue", ms=4, lw=1.6,
                    label="object space")
            ax.plot(cen, p99, "s--", color="tab:red", ms=4, lw=1.6,
                    label="pose space")
            ax.axhline(ceil, color="0.25", ls=(0, (4, 2)), lw=1.1, zorder=6)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(lo, hi)
            ax.grid(alpha=0.3, which="both")
            tr_o = o99[0] / o99[-1] if o99[-1] else float("nan")
            tr_p = p99[0] / p99[-1] if p99[-1] else float("nan")
            ax.set_title(f"{cls}s -- {labels[ch]}\\npaired tail ratio: object "
                         f"{tr_o:.1f}x, pose {tr_p:.1f}x  (n={nb[0]}/bin)",
                         fontsize=8)
            if j == 0:
                ax.set_ylabel("sensitivity p99 in bin")
            if i == len(classes) - 1:
                ax.set_xlabel("degeneracy score $s$ (bin median)")
            if i == 0 and j == 0:
                ax.legend(fontsize=7, loc="lower left")
    fig.suptitle("Object- and pose-space sensitivity on identical examples "
                 f"(paired, n = {data[classes[0]]['n']:,} per class, equal-count "
                 f"bins)\\nhard PCA at {radius.replace('r=', 'r = ')}; "
                 + CEIL_NOTE, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ======================================================================
# 8. Retrieval against degeneracy, aggregated over seeds
# ======================================================================
def retrieval_vs_degeneracy(out_root, path,
                            arms=("no-canon", "hard-pca",
                                  "relaxed-sign(t=0.05)",
                                  "relaxed-sign(t=0.3)")):
    """Recall@1 against distance to the active stratum, averaged over seeds.

    Binned curves are the primary evidence; the near/far split is a two-bin
    summary of the same thing.  Bin edges come from the run's own stored
    binning, so the curves are averaged bin-for-bin across seeds rather than
    re-binned here.
    """
    by_seed = _all_seeds(out_root, "waymo-retrieval-*", "waymo_retrieval.json")
    if len(by_seed) < 1:
        return None
    seeds = sorted(by_seed)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))

    ax = axes[0]
    for arm, col in zip(arms, ("tab:blue", "tab:green", "tab:orange",
                               "tab:red")):
        # Bin edges are NOT comparable across seeds: the query/positive
        # sampling is seeded, so each run log-bins its own s_sign range and the
        # centres differ by more than an order of magnitude at the low end.
        # Matching by centre therefore yields nothing.  Each seed's curve is
        # instead interpolated in log s onto a common grid spanning only the
        # range all seeds actually cover, so no seed is extrapolated.
        curves = []
        for s in seeds:
            b = (by_seed[s].get("methods", {}).get(arm, {})
                 .get("recall1_bins_s_sign", {}))
            pts = sorted((e["center"], e.get("mean"))
                         for e in b.get("bins", [])
                         if e.get("n", 0) >= 5 and e.get("mean") is not None
                         and e.get("center", 0) > 0)
            if len(pts) >= 3:
                curves.append((np.log10([p[0] for p in pts]),
                               np.array([p[1] for p in pts], dtype=float)))
        if not curves:
            continue
        lo = max(c[0][0] for c in curves)
        hi = min(c[0][-1] for c in curves)
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            continue
        grid = np.linspace(lo, hi, 12)
        stack = np.vstack([np.interp(grid, gx, gy) for gx, gy in curves])
        xs = 10.0 ** grid
        mu = stack.mean(axis=0)
        sd = (stack.std(axis=0, ddof=1) if stack.shape[0] > 1
              else np.zeros_like(mu))
        ax.plot(xs, mu, "o-", ms=4, lw=1.6, color=col, label=arm)
        ax.fill_between(xs, mu - sd, mu + sd, color=col, alpha=0.18)
    ax.set_xscale("log")
    ax.set_xlabel("$s_{sign}$ (distance to the active stratum)")
    ax.set_ylabel("Recall@1 in bin")
    ax.set_title(f"(a) Binned Recall@1 against $s_{{sign}}$, mean $\\pm$ SD "
                 f"over seeds {seeds}\n(each seed's own log-spaced bins "
                 f"interpolated onto the range all seeds cover)", fontsize=8.5)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)

    # (b) the two-bin summary, with the within-seed gap
    ax = axes[1]
    xi = np.arange(len(arms))
    for off, key, lab, col in ((-0.19, "recall1_near_sigma_sign",
                               "near $\\Sigma$", "tab:red"),
                              (0.19, "recall1_far_sigma_sign",
                               "far from $\\Sigma$", "tab:blue")):
        mu, sd = [], []
        for arm in arms:
            vals = [by_seed[s]["methods"][arm][key] for s in seeds
                    if arm in by_seed[s].get("methods", {})
                    and by_seed[s]["methods"][arm].get(key) is not None]
            mu.append(np.mean(vals) if vals else np.nan)
            sd.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
        ax.bar(xi + off, mu, 0.38, yerr=sd, capsize=3, label=lab, color=col)
    ax.set_xticks(xi)
    ax.set_xticklabels([a.replace("relaxed-", "relax\n") for a in arms],
                       fontsize=7)
    ax.set_ylabel("Recall@1")
    ax.set_title("(b) Near/far summary, mean $\\pm$ across-seed SD",
                 fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7)

    fig.suptitle("The cost of relaxation is concentrated near the active "
                 "stratum, not spread uniformly", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ======================================================================
# 9. Cross-domain downstream consequence
# ======================================================================
def cross_domain_downstream(out_root, path):
    """Four domains, four different downstream consequences.

    The disagreement between the panels is the finding, so they are shown side
    by side and deliberately not reduced to a common axis.
    """
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.0))

    # (a) Waymo retrieval: near/far gap per arm, across seeds
    ax = axes[0]
    by_seed = _all_seeds(out_root, "waymo-retrieval-*", "waymo_retrieval.json")
    if by_seed:
        seeds = sorted(by_seed)
        arms = ("no-canon", "hard-pca", "relaxed-sign(t=0.05)",
                "relaxed-sign(t=0.3)", "coord-group-avg")
        mu, sd, keep = [], [], []
        for arm in arms:
            gaps = []
            for s in seeds:
                m = by_seed[s].get("methods", {}).get(arm, {})
                n_, f_ = (m.get("recall1_near_sigma_sign"),
                          m.get("recall1_far_sigma_sign"))
                if n_ is not None and f_ is not None:
                    gaps.append(f_ - n_)
            if gaps:
                keep.append(arm)
                mu.append(np.mean(gaps))
                sd.append(np.std(gaps, ddof=1) if len(gaps) > 1 else 0.0)
        if keep:
            ax.barh(np.arange(len(keep)), mu, xerr=sd, capsize=3,
                    color="tab:purple")
            ax.set_yticks(np.arange(len(keep)))
            ax.set_yticklabels([k.replace("relaxed-", "relax ") for k in keep],
                               fontsize=7)
            ax.set_xlabel("Recall@1 far $-$ near")
    ax.set_title("(a) LiDAR retrieval:\nlocalised information loss",
                 fontsize=9)
    ax.grid(alpha=0.3, axis="x")

    # (b) SPICE: force-sensitivity tail per arm
    ax = axes[1]
    r = _newest(out_root, "spice-energy-force-*", "spice_energy_force.json")
    if r:
        ms = {k: v for k, v in r["results"].get("methods", {}).items()
              if isinstance(v, dict) and not k.startswith("_")}
        rk = None
        for v in ms.values():
            ks = sorted((k for k in v if k.startswith("force_sensitivity[r=")),
                        key=lambda k: float(k.split("=")[1].rstrip("]")))
            if ks:
                rk = ks[-1]
                break
        pts = [(k, v[rk]["p99"], v.get("beats_trivial_baseline", {})
                .get("force", True)) for k, v in ms.items() if rk in v]
        pts.sort(key=lambda t: t[1])
        if pts:
            cols = ["0.6" if not learned else "tab:orange"
                    for _, _, learned in pts]
            ax.barh(np.arange(len(pts)), [p[1] for p in pts], color=cols)
            ax.set_yticks(np.arange(len(pts)))
            ax.set_yticklabels([p[0] for p in pts], fontsize=6.5)
            ax.set_xscale("log")
            ax.set_xlabel(f"$S_F$ p99 at {rk.split('[')[1].rstrip(']')}")
            ax.text(0.98, 0.03, "grey = never beat predicting zero",
                    transform=ax.transAxes, ha="right", fontsize=6,
                    color="0.35")
    ax.set_title("(b) Molecules:\ngradient-sensitivity tail", fontsize=9)
    ax.grid(alpha=0.3, axis="x", which="both")

    # (c) PCam: does the representation discontinuity reach the prediction
    ax = axes[2]
    r = _newest(out_root, "pcam-*", "pcam.json")
    if r:
        ms = r["results"].get("methods", {})
        xs, ys, lbl = [], [], []
        for k, v in ms.items():
            rep = v.get("representation_sensitivity", {}).get("p95")
            rho = (v.get("masking", {})
                   .get("spearman(rep_sens, pred_sens)", {}).get("spearman"))
            if rep is not None and rho is not None:
                xs.append(rep)
                ys.append(rho)
                lbl.append(k)
        if xs:
            ax.scatter(xs, ys, s=45, c="tab:cyan", edgecolor="k", lw=0.5,
                       zorder=3)
            for x, y, t in zip(xs, ys, lbl):
                ax.annotate(t, (x, y), fontsize=5.5,
                            xytext=(2, 3), textcoords="offset points")
            ax.axhline(0, color="0.5", lw=1, ls=":")
            ax.set_xscale("log")
            ax.set_xlabel("representation sensitivity p95")
            ax.set_ylabel("$\\rho$(rep sens, pred sens)")
    ax.set_title("(c) Images:\npropagation to the prediction", fontsize=9)
    ax.grid(alpha=0.3, which="both")

    # (d) JetClass: the soft-sort trade-off
    ax = axes[3]
    r = _newest(out_root, "jetclass-*", "jetclass.json")
    if r:
        ms = r["results"].get("methods", {})
        pts = []
        for k, v in ms.items():
            if not k.startswith("soft-sort") and k not in ("hard-sort",
                                                           "no-canon"):
                continue
            rep = v.get("representation_sensitivity", {}).get("p95")
            acc = v.get("accuracy")
            if rep is not None and acc is not None:
                pts.append((rep, acc, k))
        pts.sort()
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", ms=5,
                    lw=1.4, color="tab:green")
            for x, y, t in pts:
                ax.annotate(t.replace("soft-sort=tau=", "$\\tau$="),
                            (x, y), fontsize=5.5, xytext=(2, 4),
                            textcoords="offset points")
            ax.set_xscale("log")
            ax.set_xlabel("representation sensitivity p95")
            ax.set_ylabel("accuracy")
    ax.set_title("(d) Sets:\nstability bought almost free", fontsize=9)
    ax.grid(alpha=0.3, which="both")

    fig.suptitle("Whether a representation discontinuity reaches the "
                 "prediction depends on the task and the model: four domains, "
                 "four different answers", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ======================================================================
def build(out_root="runs", main_dir="artifacts/iclr_main",
          appendix_dir="artifacts/iclr_appendix"):
    os.makedirs(main_dir, exist_ok=True)
    os.makedirs(appendix_dir, exist_ok=True)
    made = {"main": [], "appendix": []}
    jobs = [
        ("main", active_strata, "fig_active_strata.png", {}),
        ("main", temporal_tearing, "fig_temporal_tearing.png", {}),
        ("main", object_vs_pose_paired, "fig_object_vs_pose_paired.png", {}),
        ("main", retrieval_vs_degeneracy, "fig_retrieval_vs_degeneracy.png",
         {}),
        ("main", cross_domain_downstream, "fig_cross_domain_downstream.png",
         {}),
    ]
    for where, fn, name, kw in jobs:
        d = main_dir if where == "main" else appendix_dir
        try:
            p = fn(out_root, os.path.join(d, name), **kw)
        except Exception as exc:                      # noqa: BLE001
            print(f"[paper-figures] {name}: FAILED ({type(exc).__name__}: "
                  f"{exc})")
            continue
        if p:
            made[where].append(os.path.basename(p))
        else:
            print(f"[paper-figures] {name}: skipped (inputs absent)")
    for k, v in made.items():
        if v:
            print(f"[paper-figures] {k}: {v}")
    return made


def run(*, seed=0, device=None, out_root="runs", quick=False, final=False,
        allow_dirty=False, main_dir="artifacts/iclr_main",
        appendix_dir="artifacts/iclr_appendix"):
    return build(out_root=out_root, main_dir=main_dir,
                 appendix_dir=appendix_dir)
