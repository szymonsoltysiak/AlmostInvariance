"""Metrics for probability-valued frames (Def. 2.14, Sec. 10.3).

A probability frame is represented by ``pose_samples`` (``B, K, ...`` group
elements) and ``pose_weights`` (``B, K``, non-negative, summing to 1 per row).
We record entropy, effective mode count, valid-pose coverage, mass near
symmetry-equivalent poses, and Wasserstein sensitivity.
"""
from __future__ import annotations

import numpy as np
import torch

from ..groups import Group


@torch.no_grad()
def pose_entropy(weights: torch.Tensor) -> torch.Tensor:
    """Shannon entropy of the mixture weights, ``(B,)`` (nats)."""
    w = weights.clamp_min(1e-12)
    w = w / w.sum(dim=-1, keepdim=True)
    return -(w * w.log()).sum(dim=-1)


@torch.no_grad()
def normalized_entropy(weights: torch.Tensor, grid_size: int = None) -> torch.Tensor:
    """``H(mu)/log(K)`` in ``[0,1]`` (B.11) -- grid-resolution-independent.

    ``grid_size`` defaults to the number of support points ``K``; pass the true
    grid size if the weights are already reduced to a subset.
    """
    K = grid_size or weights.shape[-1]
    return pose_entropy(weights) / max(torch.log(torch.tensor(float(K))).item(), 1e-12)


@torch.no_grad()
def effective_support(weights: torch.Tensor, rel_thresh: float = 0.1) -> torch.Tensor:
    """Number of samples carrying > ``rel_thresh`` x max weight, ``(B,)`` (B.10/B.11)."""
    w = weights / weights.sum(dim=-1, keepdim=True)
    thr = rel_thresh * w.max(dim=-1, keepdim=True).values
    return (w >= thr).float().sum(dim=-1)


@torch.no_grad()
def expected_sample_orbit_defect(samples: torch.Tensor, weights: torch.Tensor,
                                 x: torch.Tensor, group: Group) -> dict:
    """Separate ``E_{g~mu} d(g^{-1}.x, G.x)`` (per-sample fidelity) from
    ``d(E[g^{-1}.x], G.x)`` (blur of the mean) -- the B.1 distinction.

    For a genuine frame every supported pose applies a real group element, so the
    per-sample defect is ~0 (the distribution is faithful); the mean-blur defect
    can still be large.  A nonzero per-sample defect flags invalid poses.
    """
    from ..orbit import OrbitSolver
    B, K = weights.shape
    w = weights / weights.sum(dim=-1, keepdim=True)
    solver = OrbitSolver(group)
    per_sample = torch.zeros(B, device=x.device)
    mean_cloud = torch.zeros_like(x)
    for k in range(K):
        g = samples[:, k]
        ginv = group.inverse(g)
        dp = group.act(ginv, x)                       # g^{-1}.x  (on the orbit)
        d = solver.solve(dp, x).distance              # ~0 for valid poses
        per_sample += w[:, k] * d
        mean_cloud += w[:, k].view(B, *([1] * (x.dim() - 1))) * dp
    mean_blur = solver.solve(mean_cloud, x).distance
    return {"expected_sample_orbit_defect": per_sample,
            "mean_blur_orbit_defect": mean_blur}


@torch.no_grad()
def weight_perplexity(weights: torch.Tensor) -> torch.Tensor:
    """``exp(entropy)`` -- effective number of weighted components, ``(B,)``."""
    return torch.exp(pose_entropy(weights))


@torch.no_grad()
def effective_modes(samples: torch.Tensor, weights: torch.Tensor, group: Group,
                    tol: float = 0.15) -> torch.Tensor:
    """Geometric mode count: greedily cluster samples by group distance ``tol``
    and count clusters carrying > 1% of the mass. ``(B,)`` (float)."""
    B, K = weights.shape
    w = (weights / weights.sum(dim=-1, keepdim=True)).cpu()
    out = torch.zeros(B)
    for b in range(B):
        assigned = [False] * K
        cluster_mass = []
        for i in range(K):
            if assigned[i]:
                continue
            gi = samples[b, i:i + 1]
            mass = 0.0
            for j in range(K):
                if assigned[j]:
                    continue
                gj = samples[b, j:j + 1]
                if group.distance(gi, gj).item() < tol:
                    assigned[j] = True
                    mass += w[b, j].item()
            cluster_mass.append(mass)
        out[b] = sum(1 for m in cluster_mass if m > 0.01)
    return out


@torch.no_grad()
def valid_coverage(samples: torch.Tensor, group: Group, tol: float = 1e-3) -> torch.Tensor:
    """Fraction of sampled poses that are valid group elements, ``(B,)``."""
    B, K = samples.shape[0], samples.shape[1]
    flat = samples.reshape(B * K, *samples.shape[2:])
    valid = group.validate(flat, tol=tol).reshape(B, K).float()
    return valid.mean(dim=-1)


@torch.no_grad()
def symmetry_mass(samples: torch.Tensor, weights: torch.Tensor, group: Group,
                  equivalent_poses: torch.Tensor, tol: float = 0.15) -> torch.Tensor:
    """Total weight placed near any symmetry-equivalent reference pose.

    ``equivalent_poses``: ``(B, M, ...)`` the stabiliser-orbit of the true pose.
    Returns ``(B,)`` mass in ``[0, 1]``.
    """
    B, K = weights.shape
    w = weights / weights.sum(dim=-1, keepdim=True)
    M = equivalent_poses.shape[1]
    out = torch.zeros(B, device=samples.device)
    for b in range(B):
        near = torch.zeros(K, dtype=torch.bool, device=samples.device)
        for m in range(M):
            ref = equivalent_poses[b, m:m + 1].expand(K, *equivalent_poses.shape[2:])
            d = group.distance(samples[b], ref)
            near |= d < tol
        out[b] = (w[b] * near.float()).sum()
    return out


@torch.no_grad()
def mode_recall_precision(samples: torch.Tensor, weights: torch.Tensor,
                          equivalent_poses: torch.Tensor, group: Group,
                          tol: float = 0.3, weight_thresh: float = None) -> dict:
    """Mode recall/precision of a pose distribution vs the true equivalent set.

    * recall: fraction of the ``M`` symmetry-equivalent poses that have a
      significant sample within ``tol`` (did we find every valid pose?).
    * precision: fraction of significant samples that lie near some equivalent
      pose (are our modes all valid?).

    ``samples`` ``(B,K,...)``, ``weights`` ``(B,K)``, ``equivalent_poses``
    ``(B,M,...)``.  A sample is "significant" if its weight exceeds
    ``weight_thresh`` (default: 10% of the per-example max weight, which counts
    all components of a uniform finite frame and the peaks of a mixture).
    """
    B, K = weights.shape
    M = equivalent_poses.shape[1]
    w = weights / weights.sum(dim=-1, keepdim=True)
    recall = torch.zeros(B, device=samples.device)
    precision = torch.zeros(B, device=samples.device)
    for b in range(B):
        thr = weight_thresh if weight_thresh is not None else 0.1 * w[b].max()
        sig = w[b] >= thr                      # significant samples
        # distance matrix sample x equivalent-pose
        d = torch.empty(K, M, device=samples.device)
        for m in range(M):
            ref = equivalent_poses[b, m:m + 1].expand(K, *equivalent_poses.shape[2:])
            d[:, m] = group.distance(samples[b], ref)
        covered = ((d < tol) & sig.unsqueeze(1)).any(dim=0)      # (M,)
        recall[b] = covered.float().mean()
        if sig.any():
            near = (d[sig] < tol).any(dim=1)                     # (n_sig,)
            precision[b] = near.float().mean()
    return {"recall": recall, "precision": precision}


def _emd(w1: np.ndarray, w2: np.ndarray, cost: np.ndarray) -> float:
    """Exact 1-Wasserstein (earth-mover) distance via a transportation LP."""
    from scipy.optimize import linprog
    K1, K2 = cost.shape
    c = cost.reshape(-1)
    # equality constraints: row sums = w1, col sums = w2
    A_eq = []
    b_eq = []
    for i in range(K1):
        row = np.zeros(K1 * K2); row[i * K2:(i + 1) * K2] = 1
        A_eq.append(row); b_eq.append(w1[i])
    for j in range(K2):
        col = np.zeros(K1 * K2); col[j::K2] = 1
        A_eq.append(col); b_eq.append(w2[j])
    res = linprog(c, A_eq=np.array(A_eq), b_eq=np.array(b_eq),
                  bounds=[(0, None)] * (K1 * K2), method="highs")
    return float(res.fun) if res.success else float("nan")


def _reduce_support(samples, weights, m):
    """Keep the top-``m`` weighted poses per example, renormalised (keeps EMD
    tractable for large grids)."""
    B, K = weights.shape
    m = min(m, K)
    w = weights / weights.sum(dim=-1, keepdim=True)
    top = torch.topk(w, m, dim=-1).indices               # (B, m)
    s = torch.stack([samples[b][top[b]] for b in range(B)], dim=0)
    ww = torch.stack([w[b][top[b]] for b in range(B)], dim=0)
    ww = ww / ww.sum(dim=-1, keepdim=True)
    return s, ww


def _pair_w1(s0, w0, s1, w1, group):
    """W1 between two weighted pose sets using the group distance as cost."""
    K0, K1 = s0.shape[0], s1.shape[0]
    a = s0.unsqueeze(1).expand(K0, K1, *s0.shape[1:]).reshape(K0 * K1, *s0.shape[1:])
    b = s1.unsqueeze(0).expand(K0, K1, *s1.shape[1:]).reshape(K0 * K1, *s1.shape[1:])
    cost = group.distance(a, b).reshape(K0, K1).cpu().numpy()
    return _emd(w0.cpu().numpy(), w1.cpu().numpy(), cost)


@torch.no_grad()
def adversarial_wasserstein_sensitivity(prob_fn, x: torch.Tensor, group: Group,
                                        r: float = 1e-2, restarts: int = 8,
                                        support: int = 12,
                                        generator: torch.Generator | None = None) -> dict:
    """Worst-case ``W1(mu_{x+delta}, mu_x)/r`` over random perturbations of norm
    ``r`` (B.2) -- the meaningful sensitivity for probability/finite frames that
    grid methods otherwise report as ``nan``.  Sampling-based (non-differentiable
    through EMD), so it is a *lower* estimate; increase ``restarts`` to tighten.
    """
    B = x.shape[0]
    s0, w0 = prob_fn(x)
    s0, w0 = _reduce_support(s0, w0, support)
    best = torch.zeros(B)
    for _ in range(restarts):
        noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
        flat = noise.reshape(B, -1)
        flat = flat / (flat.norm(dim=1, keepdim=True) + 1e-12) * r
        s1, w1 = prob_fn(x + flat.reshape_as(x))
        s1, w1 = _reduce_support(s1, w1, support)
        for b in range(B):
            wd = _pair_w1(s0[b], w0[b], s1[b], w1[b], group)
            best[b] = max(best[b].item(), (wd / r if wd == wd else 0.0))
    return {"per_example": best, "mean": float(best.mean()),
            "max": float(best.max()), "radius": r, "restarts": restarts,
            "kind": "adversarial_wasserstein"}


@torch.no_grad()
def wasserstein_sensitivity(prob_fn, x: torch.Tensor, group: Group, r: float = 1e-2,
                            num_samples: int = 4,
                            generator: torch.Generator | None = None) -> dict:
    """Local W1 sensitivity of the pose distribution under input perturbations.

    ``prob_fn(x) -> (samples (B,K,...), weights (B,K))``.  For each example we
    perturb ``x`` by norm ``r`` and measure ``W1(mu_x, mu_{x+delta}) / r`` using
    the group distance as ground cost.
    """
    s0, w0 = prob_fn(x)
    B, K = w0.shape
    worst = torch.zeros(B)
    w0n = (w0 / w0.sum(dim=-1, keepdim=True)).cpu().numpy()
    for _ in range(num_samples):
        noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
        flat = noise.reshape(B, -1)
        flat = flat / (flat.norm(dim=1, keepdim=True) + 1e-12) * r
        s1, w1 = prob_fn(x + flat.reshape_as(x))
        w1n = (w1 / w1.sum(dim=-1, keepdim=True)).cpu().numpy()
        for b in range(B):
            # cost matrix of group distances between the two sample sets
            a = s0[b].unsqueeze(1).expand(K, s1.shape[1], *s0.shape[2:]).reshape(K * s1.shape[1], *s0.shape[2:])
            bb = s1[b].unsqueeze(0).expand(K, s1.shape[1], *s1.shape[2:]).reshape(K * s1.shape[1], *s1.shape[2:])
            cost = group.distance(a, bb).reshape(K, s1.shape[1]).cpu().numpy()
            wd = _emd(w0n[b], w1n[b], cost)
            worst[b] = max(worst[b].item(), wd / r)
    return {"per_example": worst, "mean": float(worst.mean()),
            "max": float(worst.max()), "radius": r, "kind": "wasserstein_local"}
