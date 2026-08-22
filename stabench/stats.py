"""Statistical aggregation: bootstrap CIs, effect sizes, tails, failure counts.

The plan forbids treating millions of per-example measurements as substitutes
for independent training runs, so ``seed_summary`` aggregates *across seeds*
while ``bootstrap_ci`` quantifies within-run sampling uncertainty.
"""
from __future__ import annotations

import numpy as np
import torch


def _np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI for the mean, returns ``(lo, mean, hi)``."""
    v = _np(values).reshape(-1)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(v.mean()), float(hi)


def tail_stats(values, quantiles=(0.5, 0.9, 0.95, 0.99, 1.0)):
    """Return the requested quantiles (worst-case tail) of ``values``."""
    v = _np(values).reshape(-1)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {f"q{q}": float("nan") for q in quantiles}
    return {f"q{q}": float(np.quantile(v, q)) for q in quantiles}


def cohens_d(a, b):
    """Standardised effect size between two samples."""
    a, b = _np(a).reshape(-1), _np(b).reshape(-1)
    na, nb = a.size, b.size
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / max(na + nb - 2, 1))
    return float((a.mean() - b.mean()) / (sp + 1e-12))


def failure_count(values, threshold=None):
    """Count non-finite (and optionally over-threshold) entries."""
    v = _np(values).reshape(-1)
    nan = int((~np.isfinite(v)).sum())
    over = int((v[np.isfinite(v)] > threshold).sum()) if threshold is not None else 0
    return {"nan": nan, "over_threshold": over, "total": int(v.size)}


def seed_summary(per_seed_means):
    """Aggregate a list of per-seed scalar means into mean +/- std and CI."""
    vals = _np(per_seed_means).reshape(-1)
    return {
        "n_seeds": int(vals.size),
        "mean": float(vals.mean()),
        "std": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
        "bootstrap_ci": bootstrap_ci(vals),
    }


# --- paired / clustered resampling (plan §20) -------------------------------
# Waymo frames within a track and SPICE conformers within a molecule are
# strongly correlated.  Treating them as independent would inflate every
# headline CI, so every grouped comparison must use the cluster bootstrap.


def paired_bootstrap_ci(a, b, n_boot: int = 2000, alpha: float = 0.05,
                        seed: int = 0, statistic=np.mean):
    """Paired bootstrap CI for ``statistic(a) - statistic(b)`` on the SAME examples.

    ``a`` and ``b`` must be aligned per-example arrays (same test examples, same
    order).  Resampling example *indices* (not the two samples independently)
    preserves the pairing, which is what makes the comparison much tighter than
    two independent CIs.  Returns the observed difference, its CI, and the
    fraction of resamples on the other side of zero (a bootstrap p-value).
    """
    a, b = _np(a).reshape(-1), _np(b).reshape(-1)
    if a.size != b.size:
        raise ValueError(f"paired arrays must align: {a.size} vs {b.size}")
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size == 0:
        return {"diff": float("nan"), "ci95": [float("nan")] * 2, "n": 0,
                "p_bootstrap": float("nan"), "n_dropped": int((~ok).sum())}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    diffs = statistic(a[idx], axis=1) - statistic(b[idx], axis=1)
    obs = float(statistic(a) - statistic(b))
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    p = float(min((diffs <= 0).mean(), (diffs >= 0).mean()) * 2)
    return {"diff": obs, "ci95": [float(lo), float(hi)], "n": int(a.size),
            "p_bootstrap": min(p, 1.0), "n_dropped": int((~ok).sum())}


def grouped_bootstrap_ci(values, groups, n_boot: int = 2000, alpha: float = 0.05,
                         seed: int = 0, statistic=np.mean):
    """Cluster (grouped) bootstrap CI: resample whole GROUPS, not examples.

    Use for correlated observations -- Waymo frames sharing a ``track_id``,
    SPICE conformers sharing a molecule.  Resampling clusters with replacement
    and pooling all their members propagates the within-cluster correlation into
    the CI, so the interval reflects the number of independent *tracks* rather
    than the number of frames.

    Returns the CI plus ``n_groups`` (the real effective sample size) so reports
    can show it, per the plan's "sample counts shown" gate.
    """
    v = _np(values).reshape(-1)
    g = _np(groups).reshape(-1)
    if v.size != g.size:
        raise ValueError(f"values/groups must align: {v.size} vs {g.size}")
    ok = np.isfinite(v)
    v, g = v[ok], g[ok]
    uniq, inv = np.unique(g, return_inverse=True)
    if uniq.size == 0:
        return {"mean": float("nan"), "ci95": [float("nan")] * 2,
                "n": 0, "n_groups": 0}
    # Flat membership layout so each resample is pure fancy indexing rather
    # than a Python-level concatenation of thousands of small arrays: with
    # ~10^3 groups and 10^3 resamples the loop version dominates runtime.
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv, minlength=uniq.size)
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
    rng = np.random.default_rng(seed)
    stats_ = np.empty(n_boot)
    for t in range(n_boot):
        pick = rng.integers(0, uniq.size, size=uniq.size)
        c = counts[pick]
        total = int(c.sum())
        if total == 0:
            stats_[t] = np.nan
            continue
        # index of each element within its selected group
        within = np.arange(total) - np.repeat(np.cumsum(c) - c, c)
        sel = order[np.repeat(offsets[pick], c) + within]
        stats_[t] = statistic(v[sel])
    finite = stats_[np.isfinite(stats_)]
    if finite.size == 0:
        return {"mean": float(statistic(v)), "ci95": [float("nan")] * 2,
                "n": int(v.size), "n_groups": int(uniq.size),
                "bootstrap": "cluster"}
    lo, hi = np.quantile(finite, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(statistic(v)), "ci95": [float(lo), float(hi)],
            "n": int(v.size), "n_groups": int(uniq.size),
            "bootstrap": "cluster"}


def _rank(x):
    """Average-tie ranks (so ties do not fabricate a monotone relationship)."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=float)
    sx = x[order]
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def spearman(x, y) -> float:
    """Spearman rank correlation with proper average-tie handling."""
    x, y = _np(x).reshape(-1), _np(y).reshape(-1)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3:
        return float("nan")
    rx, ry = _rank(x), _rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def spearman_ci(x, y, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0,
                groups=None):
    """Spearman rho with a bootstrap CI and sample count (plan §20).

    The plan prefers Spearman over Pearson for degeneracy/sensitivity
    relationships because those are strongly monotone but far from linear.
    Pass ``groups`` to bootstrap over clusters instead of examples.
    """
    x, y = _np(x).reshape(-1), _np(y).reshape(-1)
    ok = np.isfinite(x) & np.isfinite(y)
    if groups is not None:
        g = _np(groups).reshape(-1)[ok]
    x, y = x[ok], y[ok]
    if x.size < 3:
        return {"spearman": float("nan"), "ci95": [float("nan")] * 2, "n": int(x.size)}
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    if groups is None:
        idx = rng.integers(0, x.size, size=(n_boot, x.size))
        for t in range(n_boot):
            vals[t] = spearman(x[idx[t]], y[idx[t]])
    else:
        uniq, inv = np.unique(g, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        counts = np.bincount(inv, minlength=uniq.size)
        offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
        for t in range(n_boot):
            pick = rng.integers(0, uniq.size, size=uniq.size)
            c = counts[pick]
            total = int(c.sum())
            if total == 0:
                vals[t] = np.nan
                continue
            within = np.arange(total) - np.repeat(np.cumsum(c) - c, c)
            sel = order[np.repeat(offsets[pick], c) + within]
            vals[t] = spearman(x[sel], y[sel])
    finite = vals[np.isfinite(vals)]
    lo, hi = (np.quantile(finite, [alpha / 2, 1 - alpha / 2])
              if finite.size else (float("nan"),) * 2)
    out = {"spearman": spearman(x, y), "ci95": [float(lo), float(hi)],
           "n": int(x.size), "n_boot_finite": int(finite.size)}
    if groups is not None:
        out["n_groups"] = int(np.unique(g).size)
        out["bootstrap"] = "cluster"
    return out


def pearson(x, y) -> float:
    x, y = _np(x).reshape(-1), _np(y).reshape(-1)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


# --- confounder control (plan §21) -----------------------------------------


def stratified_spearman(x, y, confounder, n_strata: int = 5, seed: int = 0):
    """Spearman(x, y) computed WITHIN strata of a confounder, then pooled.

    This is the plan's §21 test: "determine whether eigengap remains predictive
    beyond basic sparsity".  If the overall correlation is driven entirely by a
    confounder (e.g. sparse objects are both more isotropic AND noisier), the
    within-stratum correlations collapse toward zero while the overall one stays
    large.  Reports every stratum so a partially-surviving effect is visible
    rather than averaged away.
    """
    x, y, c = _np(x).reshape(-1), _np(y).reshape(-1), _np(confounder).reshape(-1)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(c)
    x, y, c = x[ok], y[ok], c[ok]
    if x.size < 3 * n_strata:
        return {"overall": spearman(x, y), "strata": [], "pooled": float("nan"),
                "n": int(x.size), "note": "too few samples to stratify"}
    edges = np.quantile(c, np.linspace(0, 1, n_strata + 1))
    edges = np.unique(edges)
    strata = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (c >= lo) & (c <= hi)
        if sel.sum() < 3:
            continue
        strata.append({
            "confounder_range": [float(lo), float(hi)],
            "n": int(sel.sum()),
            "spearman": spearman(x[sel], y[sel]),
            "confounder_median": float(np.median(c[sel])),
        })
    weights = np.array([s["n"] for s in strata], dtype=float)
    rhos = np.array([s["spearman"] for s in strata], dtype=float)
    good = np.isfinite(rhos)
    pooled = (float((rhos[good] * weights[good]).sum() / weights[good].sum())
              if good.any() else float("nan"))
    overall = spearman(x, y)
    return {"overall": overall, "pooled_within_strata": pooled,
            "strata": strata, "n": int(x.size), "n_strata": len(strata),
            "attenuation": (float(1.0 - pooled / overall)
                            if np.isfinite(pooled) and abs(overall) > 1e-9
                            else float("nan"))}


def partial_spearman(x, y, confounders):
    """Rank-space partial correlation: Spearman of the residuals of x and y after
    linearly regressing out one or more confounders (in rank space).

    Complements :func:`stratified_spearman`: stratification is assumption-free
    but coarse, residualisation handles several confounders at once but assumes
    a monotone-linear confounder effect in rank space.  Report both.
    """
    x, y = _np(x).reshape(-1), _np(y).reshape(-1)
    if not isinstance(confounders, (list, tuple)):
        confounders = [confounders]
    C = [_np(c).reshape(-1) for c in confounders]
    ok = np.isfinite(x) & np.isfinite(y)
    for c in C:
        ok &= np.isfinite(c)
    x, y = x[ok], y[ok]
    C = [c[ok] for c in C]
    if x.size < 3 + len(C):
        return {"partial_spearman": float("nan"), "n": int(x.size)}
    rx, ry = _rank(x), _rank(y)
    Z = np.column_stack([_rank(c) for c in C] + [np.ones(x.size)])

    def resid(v):
        beta, *_ = np.linalg.lstsq(Z, v, rcond=None)
        return v - Z @ beta

    ex, ey = resid(rx), resid(ry)
    if ex.std() == 0 or ey.std() == 0:
        return {"partial_spearman": float("nan"), "n": int(x.size)}
    return {"partial_spearman": float(np.corrcoef(ex, ey)[0, 1]),
            "raw_spearman": spearman(x, y),
            "n_confounders": len(C), "n": int(x.size)}


# --- power-law fitting (plan §20) ------------------------------------------


def loglog_fit(x, y, n_boot: int = 1000, seed: int = 0, fit_range=None):
    """Fit ``log y = slope * log x + b`` with a bootstrap CI over the slope.

    The plan requires the regression to run "in log-log space only over a
    documented range" and that poor fit not be hidden, so the returned dict
    carries ``fit_range``, ``r2`` and ``n`` alongside the slope.  Callers plot
    the raw binned data next to the fitted line.
    """
    x, y = _np(x).reshape(-1), _np(y).reshape(-1)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if fit_range is not None:
        lo, hi = fit_range
        ok &= (x >= lo) & (x <= hi)
    lx, ly = np.log(x[ok]), np.log(y[ok])
    if lx.size < 3:
        return {"slope": float("nan"), "n": int(lx.size),
                "fit_range": list(fit_range) if fit_range else None}
    slope, b = np.polyfit(lx, ly, 1)
    pred = slope * lx + b
    ss_res = float(((ly - pred) ** 2).sum())
    ss_tot = float(((ly - ly.mean()) ** 2).sum())
    rng = np.random.default_rng(seed)
    slopes = np.empty(n_boot)
    for t in range(n_boot):
        idx = rng.integers(0, lx.size, lx.size)
        slopes[t] = np.polyfit(lx[idx], ly[idx], 1)[0]
    lo_s, hi_s = np.quantile(slopes, [0.025, 0.975])
    return {"slope": float(slope), "intercept": float(b),
            "ci95": [float(lo_s), float(hi_s)],
            "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
            "n": int(lx.size),
            "fit_range": [float(np.exp(lx.min())), float(np.exp(lx.max()))],
            "requested_range": list(fit_range) if fit_range else None}


# --- binning helpers (plan §3.4) -------------------------------------------


def conditioned_bins(score, value, n_bins: int = 10, mode: str = "quantile",
                     quantiles=(0.5, 0.9, 0.95, 0.99)):
    """Bin ``value`` by ``score`` and return per-bin tail statistics + counts.

    ``mode='quantile'`` gives equal-population bins; ``mode='log'`` gives equal
    log-width bins.  The plan asks for BOTH, and for sample counts per bin to be
    reported (a p99 computed from 4 points is not a p99).
    """
    s, v = _np(score).reshape(-1), _np(value).reshape(-1)
    ok = np.isfinite(s) & np.isfinite(v)
    s, v = s[ok], v[ok]
    if s.size == 0:
        return {"mode": mode, "bins": [], "n": 0}
    if mode == "quantile":
        edges = np.unique(np.quantile(s, np.linspace(0, 1, n_bins + 1)))
    elif mode == "log":
        pos = s[s > 0]
        if pos.size == 0:
            return {"mode": mode, "bins": [], "n": int(s.size),
                    "note": "no positive scores; log bins undefined"}
        edges = np.geomspace(pos.min(), pos.max(), n_bins + 1)
    else:
        raise ValueError(f"unknown mode '{mode}'")
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (s >= lo) & (s <= hi)
        if sel.sum() == 0:
            continue
        vv = v[sel]
        row = {"lo": float(lo), "hi": float(hi),
               "center": float(np.sqrt(lo * hi)) if mode == "log" and lo > 0
               else float(0.5 * (lo + hi)),
               "n": int(sel.sum()), "mean": float(vv.mean()),
               "score_median": float(np.median(s[sel]))}
        for q in quantiles:
            row[f"q{q}"] = float(np.quantile(vv, q))
        bins.append(row)
    return {"mode": mode, "bins": bins, "n": int(s.size),
            "n_bins_populated": len(bins)}


def threshold_sweep(score, thresholds=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2),
                    value=None):
    """``P(score < t)`` for every ``t`` -- and, if ``value`` is given, the mean of
    ``value`` on each side of ``t``.

    Implements the plan's rule that "near singular" is never defined by one
    arbitrary threshold: the whole sweep is reported.
    """
    s = _np(score).reshape(-1)
    s = s[np.isfinite(s)]
    rows = []
    for t in thresholds:
        near = s < t
        row = {"threshold": float(t), "fraction_below": float(near.mean()),
               "n_below": int(near.sum()), "n_total": int(s.size)}
        if value is not None:
            v = _np(value).reshape(-1)
            v = v[np.isfinite(_np(score).reshape(-1))]
            if v.size == s.size:
                row["value_mean_below"] = (float(v[near].mean()) if near.any()
                                           else float("nan"))
                row["value_mean_above"] = (float(v[~near].mean()) if (~near).any()
                                           else float("nan"))
                row["value_p99_below"] = (float(np.quantile(v[near], 0.99))
                                          if near.sum() > 1 else float("nan"))
        rows.append(row)
    return rows
