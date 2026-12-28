"""Offline operating-point evaluation from cached per-rotation logits (N,4,2).

Because dense and sparse execution are numerically equivalent (Gate G2), every
weighted-frame operating point can be evaluated from the logits of all four
rotations; compute (E[N_eval]) is counted from the weights' supports and
wall-clock latency is measured separately (latency.py).
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.stats import spearmanr

import mafw

T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306}
T95 = {2: 6.314, 3: 2.920, 4: 2.353, 5: 2.132, 6: 2.015, 7: 1.943, 8: 1.895, 9: 1.860}


def method_weights(th, meta, name, D_full=None):
    s = torch.from_numpy(meta["scores"])
    base, _, b = name.partition("@")
    if base in ("hard", "uniform"):
        return mafw.weights_for(base, s).numpy(), None
    if base == "softmax":
        return mafw.softmax_weights(s, th["softmax_tau"]["tau"]).numpy(), th["softmax_tau"]["tau"]
    if base in ("sparsemax", "smooth"):
        t = th[base][b]["t"]
        return mafw.weights_for(base, s, t).numpy(), t
    if base == "randalloc":
        p = th["random_allocation_p"][b]
        return mafw.random_allocation_weights(s, torch.from_numpy(meta["u"]), p).numpy(), None
    if base == "histalloc":
        hist = th["support_histogram_val"][f"sparsemax@{b}"]
        return mafw.histogram_allocation_weights(s, torch.from_numpy(meta["u"]),
                                                 torch.from_numpy(meta["u2"]), hist).numpy(), None
    if base == "oracle":
        p = th["random_allocation_p"][b]
        w = mafw.hard_weights(s).numpy()
        k = int(round(p * s.shape[0]))
        top = np.argsort(-D_full, kind="stable")[:k]
        w[top] = 0.25
        return w, None
    raise ValueError(name)


def operating_point(th, meta, logits, name, D_full, h_full):
    w, t = method_weights(th, meta, name, D_full)
    h = (w[..., None] * logits).sum(1)
    y = meta["y"]
    n = (w > 0).sum(-1)
    if name in ("softmax", "uniform"):        # dense strategies: always q passes
        n = np.full_like(n, w.shape[-1])
    R = np.linalg.norm(h - h_full, axis=-1)
    l1 = np.abs(w - 0.25).sum(-1)
    bound = D_full / 2.0 * l1
    out = {"auroc": mafw.auroc(h[:, 1] - h[:, 0], y),
           "accuracy": float(((h[:, 1] > h[:, 0]).astype(int) == y).mean()),
           "mean_n_eval": float(n.mean()),
           "support_hist": [float((n == k).mean()) for k in (1, 2, 3, 4)],
           "R_t": {"mean": float(R.mean()), "median": float(np.median(R)),
                   "p90": float(np.quantile(R, .9)), "p95": float(np.quantile(R, .95)),
                   "p99": float(np.quantile(R, .99)), "max": float(R.max())},
           "R_bound_violations": int((R > bound + 1e-6 * (1 + bound)).sum()),
           "R_bound_max_slack_ratio": float(np.max(R / np.maximum(bound, 1e-30))),
           "mean_w_l1_from_uniform": float(l1.mean())}
    if t is not None:
        s = torch.from_numpy(meta["scores"])
        gaps = mafw.ordered_gaps(s).numpy()
        g = gaps[:, 0]
        out.update({"t": t, "t_over_C": t / mafw.C_PCAM, "F_t": float((g < t).mean()),
                    "F_2t": float((g < 2 * t).mean())})
        if name.startswith(("sparsemax", "smooth")):
            F = out["F_t"]
            e = out["mean_n_eval"] - 1.0
            out["envelope"] = {"F": F, "E[N]-1": e, "(q-1)F": 3 * F,
                               "holds": bool(F <= e + 1e-12 and e <= 3 * F + 1e-12)}
        if name.startswith("smooth"):
            ident = float((gaps < t).sum(-1).mean())
            out["smooth_identity"] = {"E[N]-1": out["mean_n_eval"] - 1.0,
                                      "sum_j P(gap_j<t)": ident,
                                      "abs_diff": abs(out["mean_n_eval"] - 1.0 - ident),
                                      "pointwise_exact": bool(((gaps < t).sum(-1) + 1 == n).all())}
        if name.startswith("sparsemax"):
            wsm = mafw.smooth_compact_weights(s, t).numpy()
            out["support_subset_of_smooth_same_t"] = bool(((w > 0) <= (wsm > 0)).all())
    return out, h


def frame_diagnostics(meta, logits):
    """D_phi,full, h_full and their relation to the score margin g."""
    diffs = logits[:, :, None, :] - logits[:, None, :, :]
    D_full = np.linalg.norm(diffs, axis=-1).max(axis=(1, 2))
    h_full = logits.mean(1)
    g = mafw.margin(torch.from_numpy(meta["scores"])).numpy()
    rho = spearmanr(g, D_full)
    dec = np.quantile(g, np.linspace(0, 1, 11))
    bins = []
    for i in range(10):
        m = (g >= dec[i]) & (g <= dec[i + 1])
        bins.append({"g_lo": float(dec[i]), "g_hi": float(dec[i + 1]),
                     "D_full_mean": float(D_full[m].mean()), "D_full_median": float(np.median(D_full[m]))})
    return D_full, h_full, {"spearman_g_Dfull": float(rho.statistic),
                            "spearman_p": float(rho.pvalue), "g_decile_bins": bins,
                            "D_full_mean": float(D_full.mean())}


def paired_summary(a: dict, b: dict) -> dict:
    """Seed-paired difference a - b (dicts seed->value): mean, sd, t-CI, one-sided LCB."""
    seeds = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in seeds])
    n = d.size
    out = {"per_seed": {str(s): float(v) for s, v in zip(seeds, d)}, "n": int(n),
           "mean": float(d.mean()), "sd": float(d.std(ddof=1)) if n > 1 else float("nan")}
    if n > 1:
        se = out["sd"] / np.sqrt(n)
        out["ci95"] = [out["mean"] - T975[n] * se, out["mean"] + T975[n] * se]
        out["lcb95_one_sided"] = out["mean"] - T95[n] * se
    return out


def mean_sd(vals: dict) -> dict:
    v = np.array(list(vals.values()), dtype=float)
    return {"per_seed": {str(k): float(x) for k, x in vals.items()}, "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if v.size > 1 else float("nan"), "n": int(v.size)}
