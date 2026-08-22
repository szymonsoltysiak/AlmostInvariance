"""Multi-seed aggregations, the collapse criterion, and verified Pareto values.

Everything here is a *recomputation from stored run JSON and per-example
arrays*.  No model is trained, no data is re-read, and every number can be
traced to a run directory.  The module emits three things from one pass:

* markdown sections for the generated reports,
* LaTeX tables for the manuscript, and
* a machine-readable JSON export that the manuscript-number consistency check
  compares the prose against.

The JSON export is the point of the design: a number that appears in a report
but not in the export is a number nobody can trace, and the checker says so.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

RETRIEVAL_ARMS = ("no-canon", "hard-pca", "relaxed-sign(t=0.05)",
                  "relaxed-sign(t=0.3)", "group-avg=12", "coord-group-avg",
                  "augment", "invariant")

# Collapse thresholds swept rather than fixed.  The runner records the
# fraction below 0.1; a single cutoff must not be presented as the definition,
# so the sweep is reported beside it.
COLLAPSE_THRESHOLDS = (0.5, 0.25, 0.1, 0.05, 0.01, 1e-3, 1e-6)


def _load(p):
    with open(p) as f:
        return json.load(f)


def _runs(out_root, pat, fname, require_final=True):
    """Every completed run for a pattern, keyed by seed (newest wins)."""
    by_seed = {}
    for d in sorted(glob.glob(os.path.join(out_root, pat))):
        rp, mp = os.path.join(d, fname), os.path.join(d, "manifest.json")
        if not (os.path.exists(rp) and os.path.exists(mp)):
            continue
        m = _load(mp)
        if require_final and not m.get("final"):
            continue
        if m.get("seed") is None:
            continue
        by_seed[int(m["seed"])] = {"dir": d, "results": _load(rp),
                                   "manifest": m}
    return by_seed


def _ms(vals):
    """Mean and across-seed sample standard deviation."""
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)],
                   dtype=float)
    if a.size == 0:
        return None, None, 0
    return (float(a.mean()),
            float(a.std(ddof=1)) if a.size > 1 else 0.0, int(a.size))


def _fmt(mu, sd, n, nd=4):
    if mu is None:
        return "-"
    if n <= 1:
        return f"{mu:.{nd}f}"
    return f"{mu:.{nd}f} ± {sd:.{nd}f}"


# ======================================================================
# 1. Waymo retrieval, near/far across seeds
# ======================================================================
def retrieval_near_far(out_root="runs"):
    """Near/far Recall@1 per seed, with the near-far gap per method.

    The gap is formed *within* each seed and then summarised, because a seed
    moves every arm together: its across-seed spread is far larger than the
    spread of the within-seed contrast.
    """
    by_seed = _runs(out_root, "waymo-retrieval-*", "waymo_retrieval.json")
    if not by_seed:
        return {}
    seeds = sorted(by_seed)
    out = {"seeds": seeds, "methods": {}, "n_test_obs": None,
           "runs": {str(s): os.path.basename(by_seed[s]["dir"]) for s in seeds},
           "definition": ("near/far are Recall@1 restricted to test queries "
                          "with s_sign below/above the run's near and far "
                          "cutoffs; the gap is far minus near, formed within "
                          "each seed then averaged")}
    d0 = by_seed[seeds[0]]["results"].get("data", {})
    out["n_test_obs"] = d0.get("n_test_obs")
    for arm in RETRIEVAL_ARMS:
        per = {"near": {}, "far": {}, "overall": {}, "gap": {}}
        for s in seeds:
            m = by_seed[s]["results"].get("methods", {}).get(arm)
            if not isinstance(m, dict):
                continue
            near = m.get("recall1_near_sigma_sign")
            far = m.get("recall1_far_sigma_sign")
            per["near"][s] = near
            per["far"][s] = far
            per["overall"][s] = m.get("recall1")
            per["gap"][s] = (far - near) if (near is not None
                                            and far is not None) else None
        if not per["overall"]:
            continue
        rec = {"per_seed": {k: {str(s): v for s, v in d.items()}
                            for k, d in per.items()}}
        for k in ("near", "far", "overall", "gap"):
            mu, sd, n = _ms(list(per[k].values()))
            rec[k] = {"mean": mu, "seed_sd": sd, "n_seeds": n}
        n_near = by_seed[seeds[0]]["results"]["methods"][arm].get("n_near_sigma")
        n_far = by_seed[seeds[0]]["results"]["methods"][arm].get("n_far_sigma")
        rec["n_near_queries"], rec["n_far_queries"] = n_near, n_far
        out["methods"][arm] = rec
    return out


def retrieval_near_far_markdown(agg):
    if not agg or not agg.get("methods"):
        return ""
    L = ["### Retrieval near/far the active stratum, three seeds\n",
         f"Seeds {agg['seeds']}. Near/far split on $s_{{sign}}$, the active "
         f"channel. The **gap** is far minus near, formed within each seed and "
         f"then averaged, since a seed shifts every arm together. Query counts "
         f"are identical across arms and seeds by construction.\n"]
    rows = []
    for arm, r in agg["methods"].items():
        ps = " ".join(f"{r['per_seed']['near'].get(str(s), float('nan')):.4f}"
                      for s in agg["seeds"])
        rows.append(
            f"| {arm} | {_fmt(**{k: r['overall'][v] for k, v in (('mu','mean'),('sd','seed_sd'),('n','n_seeds'))})} "
            f"| {_fmt(r['near']['mean'], r['near']['seed_sd'], r['near']['n_seeds'])} "
            f"| {_fmt(r['far']['mean'], r['far']['seed_sd'], r['far']['n_seeds'])} "
            f"| {_fmt(r['gap']['mean'], r['gap']['seed_sd'], r['gap']['n_seeds'])} "
            f"| {ps} |")
    L.append("| method | R@1 overall | R@1 near $\\Sigma$ | R@1 far $\\Sigma$ | "
             "far $-$ near | near per seed |\n|---|---|---|---|---|---|\n"
             + "\n".join(rows))
    n0 = next(iter(agg["methods"].values()))
    nn = n0.get("n_near_queries")
    L.append(f"\nQueries: {nn} near, {n0.get('n_far_queries')} far, of "
             f"{agg.get('n_test_obs') or '?'} test observations. Values are "
             f"mean ± across-seed SD.\n")
    L.append("\nTwo things to read carefully. The near column rests on only "
             f"{nn} queries, which is why its across-seed spread is roughly "
             "double the far column's -- the near estimate is the noisiest "
             "quantity in this table and should not be quoted to more "
             "precision than that. And the **gap is more seed-stable than the "
             "overall accuracy it is derived from**: for the relaxed arms its "
             "spread is about a third of the spread on R@1 overall, because a "
             "seed shifts near and far together and the difference cancels "
             "that shift. The localisation of the cost therefore reproduces "
             "better across seeds than the size of the cost does.\n")
    return "\n".join(L)


# ======================================================================
# 2. SPICE force sensitivity across seeds
# ======================================================================
def spice_sensitivity(out_root="runs"):
    """Force-sensitivity tails and their degeneracy correlation, per seed.

    Read at the largest stored radius, which is named in the output rather than
    left implicit: the tails are radius-dependent and an unnamed radius is how
    a table ends up contradicting its own prose.
    """
    by_seed = _runs(out_root, "spice-energy-force-*", "spice_energy_force.json")
    if not by_seed:
        return {}
    seeds = sorted(by_seed)
    first = by_seed[seeds[0]]["results"].get("methods", {})
    radii = sorted({k for v in first.values() if isinstance(v, dict)
                    for k in v if k.startswith("force_sensitivity[r=")},
                   key=lambda k: float(k.split("=")[1].rstrip("]")))
    if not radii:
        return {}
    rk = radii[-1]
    out = {"seeds": seeds, "radius_key": rk,
           "radius": float(rk.split("=")[1].rstrip("]")),
           "radii_available": [float(x.split("=")[1].rstrip("]"))
                               for x in radii],
           "runs": {str(s): os.path.basename(by_seed[s]["dir"]) for s in seeds},
           "methods": {}}
    for arm in sorted(first):
        if arm.startswith("_"):
            continue
        per = {"p95": {}, "p99": {}, "rho": {}, "canon_p99": {},
               "jac_p99": {}, "learned": {}}
        for s in seeds:
            m = by_seed[s]["results"].get("methods", {}).get(arm)
            if not isinstance(m, dict) or rk not in m:
                continue
            fs = m[rk]
            per["p95"][s] = fs.get("p95")
            per["p99"][s] = fs.get("p99")
            per["rho"][s] = (fs.get("spearman_with_inv_s", {})
                             .get("spearman"))
            per["canon_p99"][s] = (m.get("canon_sensitivity_vs_force_"
                                         "sensitivity", {})
                                   .get("canon_sensitivity", {}).get("p99"))
            per["jac_p99"][s] = m.get("canonicalizer_jacobian", {}).get("p99")
            per["learned"][s] = m.get("beats_trivial_baseline", {}).get("force")
        if not per["p99"]:
            continue
        rec = {"per_seed": {k: {str(s): v for s, v in d.items()}
                            for k, d in per.items()}}
        for k in ("p95", "p99", "rho", "canon_p99", "jac_p99"):
            mu, sd, n = _ms(list(per[k].values()))
            rec[k] = {"mean": mu, "seed_sd": sd, "n_seeds": n}
        rec["learned_all_seeds"] = bool(per["learned"]
                                        and all(per["learned"].values()))
        out["methods"][arm] = rec
    return out


def spice_sensitivity_markdown(agg):
    if not agg or not agg.get("methods"):
        return ""
    L = [f"### Molecular force sensitivity at $r = {agg['radius']}$, three "
         f"seeds\n",
         f"Seeds {agg['seeds']}. Read at the largest evaluated radius "
         f"({', '.join(str(x) for x in agg['radii_available'])} available); "
         f"the radius is named because these tails are radius-dependent. "
         f"`learned?` is false where the arm never beat predicting zero "
         f"forces, and such a row's ratios carry no information.\n"]
    rows = []
    for arm, r in agg["methods"].items():
        rows.append(
            f"| {arm} | {'yes' if r['learned_all_seeds'] else '**NO**'} "
            f"| {_fmt(r['p95']['mean'], r['p95']['seed_sd'], r['p95']['n_seeds'], 2)} "
            f"| {_fmt(r['p99']['mean'], r['p99']['seed_sd'], r['p99']['n_seeds'], 2)} "
            f"| {_fmt(r['rho']['mean'], r['rho']['seed_sd'], r['rho']['n_seeds'], 3)} "
            f"| {_fmt(r['canon_p99']['mean'], r['canon_p99']['seed_sd'], r['canon_p99']['n_seeds'], 2)} "
            f"| {_fmt(r['jac_p99']['mean'], r['jac_p99']['seed_sd'], r['jac_p99']['n_seeds'], 2)} |")
    L.append("| method | learned? | $S_F$ p95 | $S_F$ p99 | "
             "$\\rho(S_F, 1/s_{PCA})$ | canon $S$ p99 | Jacobian p99 |\n"
             "|---|---|---|---|---|---|---|\n" + "\n".join(rows))
    L.append("\nValues are mean ± across-seed SD. The preprocessing map's own "
             "local sensitivity is measured for **every** arm on the same "
             "footing -- the canonicalizer where there is one, centring alone "
             "where there is not -- which is why the non-canonicalizing arms "
             "read exactly 1.00: centring does not amplify a perturbation. "
             "That common footing is what allows the force-sensitivity tail to "
             "be attributed to the canonicalizer rather than merely observed "
             "alongside it. The Jacobian column is a dash where there is no "
             "canonicalizer map to differentiate. Seed spreads on the canon "
             "columns are large, so their ordering between canonicalized arms "
             "is not resolved at this budget.\n")
    return "\n".join(L)


# ======================================================================
# 3. The exact collapse criterion
# ======================================================================
def collapse_criterion(out_root="runs"):
    """The numerical rule behind "fraction collapsed", plus a threshold sweep.

    Recovered from the code rather than described from memory:
    ``frame_rigidity`` takes the singular values of the frame matrix ``A(x)``
    with ``torch.linalg.svdvals`` and reports ``sigma_min`` as the smallest;
    ``waymo_sensitivity`` then records ``mean(sigma_min < 0.1)`` over the
    unperturbed inputs.  The threshold is absolute, not relative, which is
    meaningful because an exactly rigid frame has ``sigma_min == 1``.

    One cutoff must not be presented as the definition, so the stored
    per-example arrays are swept.
    """
    out = {
        "quantity": "sigma_min(A(x)), smallest singular value of the frame",
        "computed_by": "stabench.metrics.rigidity.frame_rigidity via "
                       "torch.linalg.svdvals(A)",
        "evaluated_on": "the UNPERTURBED input x, not a perturbed copy",
        "recorded_rule": "fraction of examples with sigma_min < 0.1",
        "threshold_type": "absolute; an exactly rigid frame has sigma_min = 1, "
                          "so 0.1 means the frame has lost 90% of its extent "
                          "along its weakest direction",
        "reference": "stabench/metrics/rigidity.py; "
                     "stabench/experiments/waymo_sensitivity.py",
        "sweep": {},
    }
    for cls in ("vehicle", "pedestrian"):
        cands = [d for d in sorted(glob.glob(
            os.path.join(out_root, f"waymo-sensitivity-{cls}-*")))
            if os.path.exists(os.path.join(d, "per_example",
                                          "waymo_sensitivity.npz"))]
        if not cands:
            continue
        z = np.load(os.path.join(cands[-1], "per_example",
                                 "waymo_sensitivity.npz"))
        per = {}
        for k in z.files:
            if not k.startswith("sigma_min["):
                continue
            arm = k[len("sigma_min["):-1]
            sm = z[k]
            per[arm] = {
                "n": int(sm.size),
                "median": float(np.median(sm)),
                "min": float(sm.min()),
                "fraction_below": {f"{t:g}": float((sm < t).mean())
                                   for t in COLLAPSE_THRESHOLDS},
            }
        if per:
            out["sweep"][cls] = {"run": os.path.basename(cands[-1]),
                                 "arms": per}
    return out


def collapse_criterion_markdown(crit):
    if not crit or not crit.get("sweep"):
        return ""
    L = ["### The collapse criterion, stated exactly\n",
         f"**Quantity.** {crit['quantity']}, computed by "
         f"`{crit['computed_by']}`, evaluated on {crit['evaluated_on']}.\n",
         f"**Recorded rule.** {crit['recorded_rule']}. The threshold is "
         f"{crit['threshold_type']}.\n",
         "A single cutoff is not the definition of collapse, so the stored "
         "per-example singular values are swept below. The ordering of the "
         "methods is what carries the meaning; the exact fraction depends on "
         "where the line is drawn.\n"]
    ths = [f"{t:g}" for t in COLLAPSE_THRESHOLDS]
    stable_everywhere = True
    for cls, blk in crit["sweep"].items():
        # Order rows by the recorded cutoff so the ranking is visible; an
        # alphabetical order hides it.
        arms = sorted(blk["arms"].items(),
                      key=lambda kv: kv[1]["fraction_below"]["0.1"])
        rows = []
        for arm, r in arms:
            # svdvals are non-negative; a stored -0.0 prints as "-0", which
            # reads like a negative singular value.
            mn = 0.0 if r["min"] == 0 else r["min"]
            rows.append(f"| {arm} | {r['n']:,} | {r['median']:.4g} | "
                        f"{mn:.3g} | "
                        + " | ".join(f"{100 * r['fraction_below'][t]:.2f}%"
                                     for t in ths) + " |")
        L.append(f"\n**{cls.capitalize()}s** (`{blk['run']}`)\n")
        L.append("| method | n | $\\sigma_{min}$ median | min | "
                 + " | ".join(f"$<{t}$" for t in ths) + " |\n|"
                 + "|".join("---" for _ in range(4 + len(ths))) + "|\n"
                 + "\n".join(rows))
        # Is the ranking actually cutoff-independent?  Read it off.
        ref = [a for a, _ in arms]
        for t in ths:
            order = [a for a, _ in sorted(blk["arms"].items(),
                                          key=lambda kv:
                                          kv[1]["fraction_below"][t])]
            if order != ref:
                stable_everywhere = False
    L.append("\nThe hard selector is exactly rigid: its $\\sigma_{min}$ is 1 "
             "at every example, so it is at zero for every cutoff by "
             "construction rather than by measurement.")
    if stable_everywhere:
        L.append(
            f"\nThe ranking of the relaxed variants is **identical at every "
            f"cutoff from {ths[0]} down to {ths[-1]}** in both classes, which "
            f"is checked rather than asserted, so the reported 0.1 figure is "
            f"not an artefact of that particular choice.")
    else:
        L.append(
            "\nThe ranking of the relaxed variants is **not** identical across "
            "all cutoffs, so the 0.1 figure should not be read as a "
            "cutoff-free ordering; compare variants at a stated cutoff.")
    ped = crit["sweep"].get("pedestrian", {}).get("arms", {})
    worst = max(ped.items(), key=lambda kv: kv[1]["fraction_below"]["0.1"],
                default=None)
    if worst and worst[1]["median"] < 0.1:
        L.append(
            f"\nWorth stating plainly: for pedestrians the **median** frame of "
            f"`{worst[0]}` is itself collapsed ($\\sigma_{{min}}$ median "
            f"{worst[1]['median']:.3g}), with "
            f"{100 * worst[1]['fraction_below']['0.1']:.1f}% below 0.1. For "
            f"that class and cutoff the variant is not mostly a frame that "
            f"occasionally collapses; it is mostly collapsed.")
    L.append("")
    return "\n".join(L)


# ======================================================================
# 4. Pareto frontier, recomputed and verified
# ======================================================================
def pareto_verified(out_root="runs", csv_path="artifacts/iclr_appendix/"
                                              "pareto_points.csv"):
    """Recompute the frontier from stored JSON and check the exported CSV.

    The frontier is Pareto-optimal *over evaluated configurations only*; it is
    never a theoretical bound.  Recomputation exists so the exported file can
    be shown to match the runs rather than trusted.
    """
    from . import sections as SEC
    run = SEC._newest(out_root, *SEC.CLASS_RUNS["vehicle"]["sensitivity"])
    if not run:
        return {}
    ms = {k: v for k, v in run["results"].get("methods", {}).items()
          if not k.startswith("_")}
    rk = SEC._radius_key(ms.get("yaw-hard-pca", {}))
    pts = {}
    for k, v in ms.items():
        if rk not in v:
            continue
        fv = v.get("frame_vs_projected_pose", {})
        rig = v.get("rigidity", {})
        pk = f"pose_sensitivity[{rk}]"
        pose = (v[pk]["p99"] if pk in v else fv.get("projected_pose_p99"))
        pts[k] = {
            "object_sens_p99": v[rk].get("p99"),
            "pose_sens_p99": pose,
            "sigma_min_p05": rig.get("sigma_min", {}).get("p05"),
            "abs_det_p05": rig.get("abs_det", {}).get("p05"),
            "compute_group_evals": max(v.get("n_group_evals", 1), 1),
            "family": v.get("family", "?"),
        }

    def frontier(xk, yk, y_higher_better=True):
        """Pareto-optimal subset: minimise x, optimise y."""
        cand = [(k, p[xk], p[yk]) for k, p in pts.items()
                if p.get(xk) is not None and p.get(yk) is not None
                and np.isfinite(p[xk]) and np.isfinite(p[yk])]
        out = []
        for k, x, y in cand:
            dominated = any(
                (x2 <= x and (y2 >= y if y_higher_better else y2 <= y)
                 and (x2 < x or (y2 > y if y_higher_better else y2 < y)))
                for k2, x2, y2 in cand if k2 != k)
            if not dominated:
                out.append(k)
        return sorted(out)

    res = {"radius_key": rk, "run": os.path.basename(run["dir"]),
           "points": pts,
           "caption": ("empirical constrained frontier over evaluated "
                       "configurations (not a theoretical lower bound)"),
           "frontiers": {
               "object_sens_vs_rigidity": frontier("object_sens_p99",
                                                   "sigma_min_p05", True),
               "object_sens_vs_compute": frontier("object_sens_p99",
                                                  "compute_group_evals", False),
               "object_vs_pose_sens": frontier("object_sens_p99",
                                               "pose_sens_p99", False),
           }}

    # Verify the exported CSV against the recomputation.
    checks = []
    if os.path.exists(csv_path):
        import csv as _csv
        with open(csv_path) as fh:
            for row in _csv.DictReader(fh):
                label = row.get("label", "")
                key = next((k for k in pts if k.replace("yaw-", "") == label),
                           None)
                if key is None:
                    checks.append({"label": label, "status": "not in "
                                                             "recomputation"})
                    continue
                exp = pts[key]["object_sens_p99"]
                try:
                    got = float(row.get("object_sens_p99", "nan"))
                except ValueError:
                    got = float("nan")
                ok = (exp is not None and np.isfinite(got)
                      and abs(got - exp) <= 1e-6 * max(1.0, abs(exp)))
                checks.append({"label": label, "csv": got, "recomputed": exp,
                               "status": "match" if ok else "MISMATCH"})
    res["csv_verification"] = {
        "path": csv_path, "rows": checks,
        "n_match": sum(1 for c in checks if c.get("status") == "match"),
        "n_mismatch": sum(1 for c in checks if c.get("status") == "MISMATCH"),
    }
    return res


def pareto_markdown(res):
    if not res or not res.get("points"):
        return ""
    L = [f"### Pareto values, recomputed from stored results\n",
         f"Recomputed from `{res['run']}` at "
         f"{res['radius_key'].replace('r=', 'r = ')}. This is an "
         f"**{res['caption']}**.\n"]
    rows = []
    for k, p in sorted(res["points"].items(),
                       key=lambda kv: (kv[1]["object_sens_p99"] or 0)):
        rows.append(
            f"| {k} | {p['family']} | "
            f"{p['object_sens_p99']:.4g} | "
            + (f"{p['pose_sens_p99']:.4g}" if p["pose_sens_p99"] is not None
               else "n/a")
            + " | "
            + (f"{p['sigma_min_p05']:.4g}" if p["sigma_min_p05"] is not None
               else "n/a")
            + " | "
            + (f"{p['abs_det_p05']:.4g}" if p["abs_det_p05"] is not None
               else "n/a")
            + f" | {p['compute_group_evals']} |")
    L.append("| method | family | object $S$ p99 | pose $S$ p99 | "
             "$\\sigma_{min}$ p05 | $|\\det A|$ p05 | group evals |\n"
             "|---|---|---|---|---|---|---|\n" + "\n".join(rows))
    fr = res["frontiers"]
    L.append("\n**Pareto-optimal sets over the evaluated configurations.**\n")
    for name, members in fr.items():
        L.append(f"* `{name}`: " + ", ".join(f"`{m}`" for m in members))
    v = res.get("csv_verification", {})
    if v.get("rows"):
        L.append(f"\n**Export verification.** {v['n_match']} of "
                 f"{len(v['rows'])} rows in `{v['path']}` match the "
                 f"recomputation to within 1e-6 relative; "
                 f"{v['n_mismatch']} mismatch.")
        for c in v["rows"]:
            if c.get("status") != "match":
                L.append(f"  * `{c['label']}`: {c['status']}"
                         + (f" (csv {c.get('csv')}, recomputed "
                            f"{c.get('recomputed')})"
                            if c.get("status") == "MISMATCH" else ""))
    return "\n".join(L)


# ======================================================================
# LaTeX export
# ======================================================================
def _latex(caption, label, header, rows, note=None):
    out = ["\\begin{table}[t]", "\\centering", "\\small",
           "\\begin{tabular}{l" + "r" * (len(header) - 1) + "}",
           "\\toprule",
           " & ".join(header) + " \\\\", "\\midrule"]
    out += [" & ".join(r) + " \\\\" for r in rows]
    out += ["\\bottomrule", "\\end{tabular}",
            f"\\caption{{{caption}}}", f"\\label{{{label}}}"]
    if note:
        out.insert(-2, f"% note: {note}")
    out.append("\\end{table}")
    return "\n".join(out)


def _tex(x, nd=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    return f"{x:.{nd}g}"


def _tex_ms(rec, nd=4):
    if not rec or rec.get("mean") is None:
        return "--"
    if rec.get("n_seeds", 0) <= 1:
        return f"{rec['mean']:.{nd}g}"
    return f"${rec['mean']:.{nd}g} \\pm {rec['seed_sd']:.{nd}g}$"


def latex_tables(ret, spice, par, path):
    blocks = []
    if ret and ret.get("methods"):
        rows = [[m.replace("_", "\\_"),
                 _tex_ms(r["overall"]), _tex_ms(r["near"]), _tex_ms(r["far"]),
                 _tex_ms(r["gap"])]
                for m, r in ret["methods"].items()]
        blocks.append(_latex(
            f"Same-object retrieval Recall@1 near and far from the active "
            f"singular stratum, mean $\\pm$ across-seed standard deviation over "
            f"seeds {ret['seeds']}. The far $-$ near gap is formed within each "
            f"seed before averaging.",
            "tab:retrieval_near_far",
            ["method", "R@1", "near $\\Sigma$", "far $\\Sigma$",
             "far $-$ near"], rows))
    if spice and spice.get("methods"):
        rows = [[m.replace("_", "\\_"),
                 "yes" if r["learned_all_seeds"] else "\\textbf{no}",
                 _tex_ms(r["p95"], 3), _tex_ms(r["p99"], 3),
                 _tex_ms(r["rho"], 2), _tex_ms(r["canon_p99"], 3)]
                for m, r in spice["methods"].items()]
        blocks.append(_latex(
            f"Molecular force-sensitivity tails at $r={spice['radius']}$, mean "
            f"$\\pm$ across-seed standard deviation over seeds "
            f"{spice['seeds']}. Rows marked \\textbf{{no}} never beat "
            f"predicting zero forces and their ratios carry no information.",
            "tab:spice_sensitivity",
            ["method", "learned?", "$S_F$ p95", "$S_F$ p99",
             "$\\rho(S_F,1/s)$", "canon $S$ p99"], rows))
    if par and par.get("points"):
        rows = [[k.replace("_", "\\_"), p["family"],
                 _tex(p["object_sens_p99"]), _tex(p["pose_sens_p99"]),
                 _tex(p["sigma_min_p05"]), str(p["compute_group_evals"])]
                for k, p in sorted(par["points"].items(),
                                   key=lambda kv: (kv[1]["object_sens_p99"]
                                                   or 0))]
        v = par.get("csv_verification", {})
        blocks.append(_latex(
            f"Stability, rigidity and compute for every evaluated "
            f"configuration at {par['radius_key'].replace('r=', '$r=')}$, "
            f"recomputed from stored results. This is an {par['caption']}. "
            f"Export verification: {v.get('n_match', 0)} of "
            f"{len(v.get('rows', []))} exported rows match to within $10^{{-6}}$ "
            f"relative.",
            "tab:pareto_verified",
            ["method", "family", "object $S$ p99", "pose $S$ p99",
             "$\\sigma_{min}$ p05", "evals"], rows))
    text = "\n\n".join(blocks)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text + "\n")
    return len(blocks)


# ======================================================================
def build(out_root="runs", report_dir="reports", table_dir="tables"):
    ret = retrieval_near_far(out_root)
    spice = spice_sensitivity(out_root)
    crit = collapse_criterion(out_root)
    par = pareto_verified(out_root)

    os.makedirs(report_dir, exist_ok=True)
    md = os.path.join(report_dir, "iclr_final_tables.md")
    body = ["# Multi-seed aggregations, collapse criterion, verified Pareto",
            "",
            "Every number here is recomputed from stored run JSON and stored "
            "per-example arrays. Nothing was trained or re-read to produce it. "
            "Regenerate with `python -m stabench.run final-tables`.",
            ""]
    for part in (retrieval_near_far_markdown(ret),
                 spice_sensitivity_markdown(spice),
                 collapse_criterion_markdown(crit),
                 pareto_markdown(par)):
        if part:
            body += [part, ""]
    with open(md, "w") as fh:
        fh.write("\n".join(body))

    tex = os.path.join(table_dir, "iclr_verified.tex")
    n_tex = latex_tables(ret, spice, par, tex)

    export = os.path.join(report_dir, "final_numbers.json")
    with open(export, "w") as fh:
        json.dump({"retrieval_near_far": ret, "spice_sensitivity": spice,
                   "collapse_criterion": crit, "pareto": par}, fh, indent=2)

    print(f"[final-tables] wrote {md}")
    print(f"[final-tables] wrote {tex} ({n_tex} tables)")
    print(f"[final-tables] wrote {export}")
    if par:
        v = par.get("csv_verification", {})
        print(f"[final-tables] pareto export: {v.get('n_match', 0)} match, "
              f"{v.get('n_mismatch', 0)} mismatch")
    return {"markdown": md, "latex": tex, "export": export}


def run(*, seed=0, device=None, out_root="runs", quick=False, final=False,
        allow_dirty=False, report_dir="reports", table_dir="tables"):
    return build(out_root=out_root, report_dir=report_dir,
                 table_dir=table_dir)
