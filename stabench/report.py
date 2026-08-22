"""Automated figures and tables.

Principal outputs (per the plan) are Pareto frontiers and metrics conditioned on
degeneracy.  All plotting uses a non-interactive backend so runs are headless.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _get(result: dict, path: str, field: str = "mean"):
    """Walk a dotted ``path`` into ``result``.  If it lands on a scalar, return
    it; if it lands on a metric dict, return its ``field`` (default ``mean``)."""
    node = result
    for p in path.split("."):
        if not isinstance(node, dict):
            return float("nan")
        node = node.get(p, {})
    if isinstance(node, (int, float)):
        return node
    if isinstance(node, dict):
        v = node.get(field, float("nan"))
        return v if isinstance(v, (int, float)) else float("nan")
    return float("nan")


def markdown_table(results: list[dict], columns: list[tuple[str, str]]) -> str:
    """Render a Markdown table. ``columns`` = list of ``(header, metric_path)``."""
    head = "| Method | " + " | ".join(h for h, _ in columns) + " |"
    sep = "|" + "---|" * (len(columns) + 1)
    lines = [head, sep]
    for r in results:
        cells = []
        for _, path in columns:
            v = _get(r, path)
            cells.append(f"{v:.4g}" if isinstance(v, (int, float)) else str(v))
        lines.append(f"| {r['method']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_pareto(results: list[dict], x_path: str, y_path: str, out_path: str,
                x_label=None, y_label=None, title="Pareto frontier"):
    """Scatter methods in a two-metric trade-off plane with labels."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for r in results:
        x, y = _get(r, x_path), _get(r, y_path)
        ax.scatter(x, y, s=60)
        ax.annotate(r["method"], (x, y), fontsize=8,
                    xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel(x_label or x_path)
    ax.set_ylabel(y_label or y_path)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def plot_conditioned(per_example: dict, score_key: str, metric_key: str,
                     out_path: str, n_bins: int = 8, title=None):
    """Plot a metric conditioned on the degeneracy score (H3).

    ``per_example`` maps keys -> per-example lists (from ``per_example_table``).
    """
    s = np.asarray(per_example[score_key], dtype=float)
    m = np.asarray(per_example[metric_key], dtype=float)
    ok = np.isfinite(s) & np.isfinite(m)
    s, m = s[ok], m[ok]
    if s.size == 0:
        return None
    edges = np.quantile(s, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(edges)
    centers, means, p95 = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (s >= lo) & (s <= hi)
        if sel.sum() == 0:
            continue
        centers.append(0.5 * (lo + hi))
        means.append(m[sel].mean())
        p95.append(np.quantile(m[sel], 0.95))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(centers, means, "o-", label="mean")
    ax.plot(centers, p95, "s--", label="p95 (tail)")
    ax.set_xlabel(f"degeneracy score ({score_key})")
    ax.set_ylabel(metric_key)
    ax.set_title(title or f"{metric_key} vs distance to singular set")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def plot_sequence(x, series: dict, out_path: str, xlabel="step", title="",
                  vlines=None):
    """Line plot of several series over a sequence (loops / morphs)."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, y in series.items():
        ax.plot(x, y, label=name)
    if vlines:
        for v in vlines:
            ax.axvline(v, color="k", ls="--", alpha=0.5)
    ax.set_xlabel(xlabel); ax.set_title(title)
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def write_markdown(path: str, title: str, sections: list[tuple[str, str]]):
    """Write a report: list of ``(heading, body)`` pairs."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(f"# {title}\n\n")
        for heading, body in sections:
            f.write(f"## {heading}\n\n{body}\n\n")
    return path


# --- plan §23 paper-facing figures -----------------------------------------


def plot_cdf(series: dict, out_path: str, xlabel="degeneracy score s",
             title="Empirical CDF of the degeneracy score", log_x=True,
             thresholds=None):
    """Figure 1: ``P(s < t)`` for one or more strata.

    ``series`` maps a stratum label to an array of scores.  A log x-axis is the
    default because the scientifically interesting region is ``s -> 0``, which a
    linear axis compresses into a single pixel.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, vals in series.items():
        v = np.asarray(vals, dtype=float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        v = np.sort(v)
        y = np.arange(1, v.size + 1) / v.size
        if log_x:
            keep = v > 0
            ax.plot(v[keep], y[keep], label=f"{label} (n={v.size})")
        else:
            ax.plot(v, y, label=f"{label} (n={v.size})")
    if log_x:
        ax.set_xscale("log")
    ax.set_yscale("log")
    if thresholds:
        for t in thresholds:
            ax.axvline(t, color="k", ls=":", alpha=0.4)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("$P(s < t)$")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def plot_degeneracy_conditioned(binned: dict, out_path: str, ylabel="sensitivity",
                                title=None, fit=None, log_y=True,
                                show_counts=True):
    """Figure 2: a metric conditioned on degeneracy, with tails and bin counts.

    ``binned`` is the output of :func:`stabench.stats.conditioned_bins`.  Plots
    p50/p95/p99 per bin and annotates the per-bin sample count, because a p99
    computed from a handful of points is not a p99 and the reader must be able
    to see that.  ``fit`` (from ``stats.loglog_fit``) overlays the fitted power
    law *next to* the raw binned data, never instead of it.
    """
    bins = binned.get("bins", [])
    if not bins:
        return None
    x = np.array([b["center"] for b in bins])
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for q, style in ((0.5, "o-"), (0.9, "^--"), (0.95, "s--"), (0.99, "d:")):
        key = f"q{q}"
        if key in bins[0]:
            ax.plot(x, [b[key] for b in bins], style, label=f"p{int(q*100)}")
    if fit and np.isfinite(fit.get("slope", float("nan"))):
        xs = np.geomspace(max(x.min(), 1e-12), x.max(), 50)
        ys = np.exp(fit["intercept"]) * xs ** fit["slope"]
        ci = fit.get("ci95", [float("nan")] * 2)
        ax.plot(xs, ys, "k-", alpha=0.6, lw=1.2,
                label=(f"fit slope {fit['slope']:.2f} "
                       f"[{ci[0]:.2f},{ci[1]:.2f}], $R^2$={fit.get('r2', float('nan')):.2f}"))
    if show_counts:
        ymin = ax.get_ylim()[0]
        for b in bins:
            ax.annotate(f"n={b['n']}", (b["center"], b["q0.5"] if "q0.5" in b else b["mean"]),
                        fontsize=6, xytext=(0, -12), textcoords="offset points",
                        ha="center", color="dimgray")
    if binned.get("mode") == "log":
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    ax.set_xlabel("degeneracy score $s$  (smaller = closer to $\\Sigma$)")
    ax.set_ylabel(ylabel)
    ax.set_title(title or f"{ylabel} conditioned on distance to $\\Sigma$")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def plot_track_panel(time, panels: dict, out_path: str, events=None,
                     title="Track case study", xlabel="frame index"):
    """Figure 3: stacked panels sharing one time axis.

    ``panels`` maps a panel label to either an array or a dict of named series.
    ``events`` marks timestamps of interest (e.g. a detected jump) across every
    panel, so a reader can see whether the degeneracy dip, the pose jump and the
    identity loss line up in time -- which is the whole point of the figure.
    """
    keys = list(panels)
    fig, axes = plt.subplots(len(keys), 1, figsize=(9, 1.8 * len(keys)),
                             sharex=True)
    if len(keys) == 1:
        axes = [axes]
    for ax, k in zip(axes, keys):
        v = panels[k]
        if isinstance(v, dict):
            for name, series in v.items():
                ax.plot(time, series, label=name, lw=1.2)
            ax.legend(fontsize=6, ncol=2)
        else:
            ax.plot(time, v, lw=1.3)
        ax.set_ylabel(k, fontsize=8)
        ax.grid(True, alpha=0.3)
        if events:
            for e in events:
                ax.axvline(e, color="crimson", ls="--", alpha=0.6)
    axes[-1].set_xlabel(xlabel)
    axes[0].set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def plot_failure_modes(binned_by_mode: dict, out_path: str,
                       title="Failure modes as $s \\to 0$"):
    """Figure 4: each method family's own failure quantity against degeneracy.

    ``binned_by_mode`` maps a panel title (e.g. "hard selector: sensitivity",
    "relaxed frame: $\\sigma_{min}$") to ``conditioned_bins`` output.  Different
    mechanisms have different units, so they get separate panels on a shared
    x-axis rather than a misleading single y-axis.
    """
    keys = [k for k, v in binned_by_mode.items() if v and v.get("bins")]
    if not keys:
        return None
    n = len(keys)
    ncol = min(n, 2)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6 * ncol, 3.6 * nrow),
                             squeeze=False)
    for i, k in enumerate(keys):
        ax = axes[i // ncol][i % ncol]
        b = binned_by_mode[k]["bins"]
        x = [r["center"] for r in b]
        ax.plot(x, [r["q0.5"] for r in b], "o-", label="p50")
        if "q0.99" in b[0]:
            ax.plot(x, [r["q0.99"] for r in b], "d:", label="p99")
        if binned_by_mode[k].get("mode") == "log":
            ax.set_xscale("log")
        ax.set_title(k, fontsize=9)
        ax.set_xlabel("$s$")
        ax.grid(True, alpha=0.3, which="both")
        ax.legend(fontsize=7)
    for j in range(n, nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def plot_pareto_families(points: list, out_path: str, x_key="sensitivity_p95",
                         y_key="task", family_key="family",
                         x_label=None, y_label=None,
                         title="Empirical constrained frontier over evaluated configurations",
                         log_x=True, annotate=True):
    """Figure 6: the empirical Pareto plane, coloured by method family.

    Titled "empirical constrained frontier over evaluated configurations"
    deliberately -- the plan is explicit that this must never be presented as a
    universal theoretical lower bound.  The traced frontier is the Pareto-optimal
    subset of the *evaluated configurations only*.
    """
    fams = sorted({p.get(family_key, "?") for p in points})
    cmap = plt.get_cmap("tab10")
    colors = {f: cmap(i % 10) for i, f in enumerate(fams)}
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for i, f in enumerate(fams):
        sel = [p for p in points if p.get(family_key, "?") == f
               and np.isfinite(p.get(x_key, np.nan)) and np.isfinite(p.get(y_key, np.nan))]
        if not sel:
            continue
        ax.scatter([p[x_key] for p in sel], [p[y_key] for p in sel],
                   s=64, color=colors[f], marker=markers[i % len(markers)],
                   label=f, alpha=0.85, edgecolors="k", linewidths=0.4)
        if annotate:
            for p in sel:
                ax.annotate(p.get("label", ""), (p[x_key], p[y_key]), fontsize=6,
                            xytext=(4, 4), textcoords="offset points")
    # Pareto front: minimise x, maximise y, over evaluated points only
    ok = [p for p in points
          if np.isfinite(p.get(x_key, np.nan)) and np.isfinite(p.get(y_key, np.nan))]
    if ok:
        srt = sorted(ok, key=lambda p: p[x_key])
        front, best = [], -np.inf
        for p in srt:
            if p[y_key] > best:
                front.append(p)
                best = p[y_key]
        ax.plot([p[x_key] for p in front], [p[y_key] for p in front],
                "k--", alpha=0.5, lw=1.0, label="empirical frontier")
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(x_label or x_key)
    ax.set_ylabel(y_label or y_key)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def latex_table(rows: list[dict], columns: list[tuple], caption="", label="",
                fmt="{:.4g}") -> str:
    """Emit a LaTeX ``tabular`` (plan §7 wants LaTeX tables as artifacts).

    ``columns`` is a list of ``(header, key)`` pairs.
    """
    def esc(s):
        return (str(s).replace("_", r"\_").replace("%", r"\%")
                .replace("&", r"\&").replace("#", r"\#"))

    spec = "l" + "r" * (len(columns) - 1)
    out = [r"\begin{table}[t]", r"\centering", r"\small",
           rf"\begin{{tabular}}{{{spec}}}", r"\toprule",
           " & ".join(esc(h) for h, _ in columns) + r" \\", r"\midrule"]
    for r in rows:
        cells = []
        for _, k in columns:
            v = r.get(k, "")
            cells.append(fmt.format(v) if isinstance(v, (int, float))
                         and not isinstance(v, bool) else esc(v))
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    if caption:
        out.append(rf"\caption{{{caption}}}")
    if label:
        out.append(rf"\label{{{label}}}")
    out.append(r"\end{table}")
    return "\n".join(out)


def write_csv(rows: list[dict], path: str, columns=None):
    """Write per-example or summary rows to CSV (plan §7 artifact)."""
    import csv
    if not rows:
        return None
    columns = columns or list(rows[0].keys())
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return path
