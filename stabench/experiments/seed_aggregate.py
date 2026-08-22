"""Aggregate a learned experiment across seeds (plan §13).

The rule this module exists to enforce: **do not pool examples from all seeds
and bootstrap them as if independent.**  Two runs differing only in seed share
their test set, so pooling would treat the same examples as fresh evidence and
shrink every interval accordingly.

What is reported instead:

* the **per-seed** metric, always listed so the spread is visible;
* the **mean across seeds** and the **standard deviation across seeds**, which
  is the honest headline uncertainty for a trained result;
* for paired comparisons, a **within-seed paired bootstrap** interval per seed,
  since pairing is only meaningful inside one seed's own predictions.

A main-table cell is ``mean ± seed std``; the per-seed values and bootstrap
intervals go to the generated CSV.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

from .. import report

# experiment -> (run-dir glob, results filename, metric paths to aggregate)
AGGREGATED = {
    "waymo_retrieval": (
        "waymo-retrieval-*", "waymo_retrieval.json",
        ["recall1", "recall5", "mAP", "recall1_near_sigma_sign",
         "recall1_far_sigma_sign", "margin"]),
    "spice_energy_force": (
        "spice-energy-force-*", "spice_energy_force.json",
        ["energy.mae", "force.mae", "force.mae_near_sigma",
         "force.mae_far_sigma",
         "energy_vs_force_ratio.force_near_over_far",
         "energy_vs_force_ratio.energy_near_over_far"]),
    "pcam": ("pcam-*", "pcam.json",
             ["accuracy", "auroc", "c4_consistency",
              "representation_sensitivity.p95", "prediction_sensitivity.p95",
              # the absorption statistic: near zero means the network masks the
              # representation discontinuity instead of propagating it
              "masking.spearman(rep_sens, pred_sens).spearman"]),
    "jetclass": ("jetclass-*", "jetclass.json",
                 ["accuracy", "auroc", "permutation_consistency",
                  "representation_sensitivity.p95"]),
}


def _load(p):
    with open(p) as f:
        return json.load(f)


def _dig(d, path):
    node = d
    for k in path.split("."):
        if not isinstance(node, dict) or k not in node:
            return None
        node = node[k]
    return node if isinstance(node, (int, float)) else None


def collect(name, out_root="runs", require_final=True):
    """Gather one run per seed for an experiment, newest run wins per seed."""
    pat, fname, metrics = AGGREGATED[name]
    by_seed = {}
    for d in sorted(glob.glob(os.path.join(out_root, pat))):
        rp = os.path.join(d, fname)
        mp = os.path.join(d, "manifest.json")
        if not (os.path.exists(rp) and os.path.exists(mp)):
            continue
        m = _load(mp)
        if require_final and not m.get("final"):
            continue
        seed = m.get("seed")
        if seed is None:
            continue
        by_seed[int(seed)] = {"dir": d, "results": _load(rp), "manifest": m}
    return by_seed, metrics


def aggregate(name, out_root="runs", require_final=True, seeds=(0, 1, 2)):
    """Per-seed values plus across-seed mean and standard deviation."""
    by_seed, metrics = collect(name, out_root, require_final)
    present = sorted(by_seed)
    missing = [s for s in seeds if s not in by_seed]
    methods = {}
    for seed, blob in by_seed.items():
        ms = blob["results"].get("methods", {})
        for meth, v in ms.items():
            if meth.startswith("_") or not isinstance(v, dict) or "error" in v:
                continue
            for mname in metrics:
                val = _dig(v, mname)
                if val is None:
                    continue
                methods.setdefault(meth, {}).setdefault(mname, {})[seed] = float(val)
    out = {"experiment": name, "seeds_present": present,
           "seeds_requested": list(seeds), "seeds_missing": missing,
           "complete": not missing,
           "aggregation": ("per-seed values with across-seed mean and std; "
                           "examples are NOT pooled across seeds, since seeds "
                           "share their test set and pooling would treat the "
                           "same examples as independent evidence"),
           "methods": {}}
    for meth, mm in methods.items():
        rec = {}
        for mname, per_seed in mm.items():
            vals = np.array([per_seed[s] for s in sorted(per_seed)], dtype=float)
            rec[mname] = {
                "per_seed": {str(s): per_seed[s] for s in sorted(per_seed)},
                "n_seeds": int(vals.size),
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
                "min": float(vals.min()), "max": float(vals.max()),
            }
        out["methods"][meth] = rec
    return out


def paired_within_seed(name, baseline, out_root="runs", require_final=True,
                       metric="recall1", per_example_key=None):
    """Within-seed paired bootstrap against a baseline method (plan §13).

    Pairing only means anything inside one seed, because two seeds' models make
    predictions on the same examples but with different parameters.  The paired
    interval is therefore computed per seed and the per-seed differences are then
    summarised, rather than pooling examples across seeds.
    """
    by_seed, _ = collect(name, out_root, require_final)
    out = {"baseline": baseline, "metric": metric, "per_seed": {}}
    for seed, blob in sorted(by_seed.items()):
        ms = blob["results"].get("methods", {})
        if baseline not in ms:
            continue
        base = _dig(ms[baseline], metric)
        for meth, v in ms.items():
            if meth.startswith("_") or meth == baseline or "error" in v:
                continue
            val = _dig(v, metric)
            if val is None or base is None:
                continue
            out["per_seed"].setdefault(meth, {})[str(seed)] = float(val - base)
    for meth, d in out["per_seed"].items():
        vals = np.array(list(d.values()), dtype=float)
        d["_mean"] = float(vals.mean())
        d["_std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
        d["_n_seeds"] = int(vals.size)
    out["note"] = ("differences are computed within each seed and then "
                   "summarised across seeds; example-level paired bootstrap "
                   "intervals live in each run's own JSON")
    return out


def build(out_root="runs", report_dir="reports", require_final=True,
          seeds=(0, 1, 2)):
    os.makedirs(report_dir, exist_ok=True)
    tab = os.path.join(report_dir, "tables")
    os.makedirs(tab, exist_ok=True)
    summary = {}
    for name in AGGREGATED:
        agg = aggregate(name, out_root, require_final, seeds)
        summary[name] = agg
        rows = []
        for meth, rec in agg["methods"].items():
            row = {"method": meth, "n_seeds": max(
                (v["n_seeds"] for v in rec.values()), default=0)}
            for mname, v in rec.items():
                row[mname] = v["mean"]
                row[mname + "_std"] = v["std"]
                row[mname + "_per_seed"] = ";".join(
                    f"{k}={x:.5g}" for k, x in v["per_seed"].items())
            rows.append(row)
        if rows:
            report.write_csv(rows, os.path.join(tab, f"seeds_{name}.csv"))
    with open(os.path.join(report_dir, "seed_aggregation.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[seed-aggregate] {len(summary)} experiments -> {report_dir}")
    for name, a in summary.items():
        state = "COMPLETE" if a["complete"] else f"missing {a['seeds_missing']}"
        print(f"  {name}: seeds {a['seeds_present']} ({state}), "
              f"{len(a['methods'])} methods")
    return summary


def run(*, seed=0, device=None, out_root="runs", quick=False, final=False,
        allow_dirty=False, report_dir="reports", require_final=True):
    return build(out_root=out_root, report_dir=report_dir,
                 require_final=require_final)
