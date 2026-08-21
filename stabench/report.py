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
