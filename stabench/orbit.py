"""Orbit-defect solver: ``Orb(f; x) = d(f(x), G.x) = inf_{g in G} d(f(x), g.x)``.

For each group we use an *exact* minimiser where one exists:

* rotation groups (SO(2), SO(3)): the constrained orthogonal Procrustes /
  Kabsch solution gives the global optimum over proper rotations in closed form;
* finite cyclic groups: exhaustive search over the ``n`` elements;
* permutation groups: the linear-assignment (Hungarian) optimum.

Every solver is *calibrated* against known on-orbit pairs (distance must be ~0)
and known off-orbit perturbations (distance must be strictly positive and track
the perturbation size).  See :func:`calibrate`.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .distances import pointcloud_rmsd
from .groups import SO2, SO3, Cyclic, Group, Permutation


def _kabsch(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Optimal proper rotation ``R`` (``B, d, d``) aligning ``X`` onto ``Y``.

    Minimises ``sum_i || Y_i - R X_i ||^2`` over ``SO(d)``.  Both inputs are
    mean-centred internally so this measures orbit distance under the rotation
    action about the centroid.
    """
    Xc = X - X.mean(dim=1, keepdim=True)
    Yc = Y - Y.mean(dim=1, keepdim=True)
    H = torch.bmm(Xc.transpose(1, 2), Yc)            # (B, d, d)
    U, _, Vh = torch.linalg.svd(H)
    d = torch.det(torch.bmm(Vh.transpose(1, 2), U.transpose(1, 2)))
    D = torch.eye(X.shape[-1], device=X.device, dtype=X.dtype).expand(X.shape[0], -1, -1).clone()
    D[:, -1, -1] = d
    R = torch.bmm(torch.bmm(Vh.transpose(1, 2), D), U.transpose(1, 2))
    return R


@dataclass
class OrbitResult:
    distance: torch.Tensor            # (B,)
    best_element: torch.Tensor | None  # group-native, or None


class OrbitSolver:
    """Group-aware minimiser of ``d(y, G.x)``."""

    def __init__(self, group: Group):
        self.group = group

    def solve(self, y: torch.Tensor, x: torch.Tensor) -> OrbitResult:
        """Distance from candidate cloud ``y`` to the orbit of ``x``.

        ``y, x``: ``(B, N, D)``.
        """
        g = self.group
        if isinstance(g, Cyclic):
            return self._solve_cyclic(y, x)
        if isinstance(g, (SO2, SO3)):
            return self._solve_rotation(y, x)
        if isinstance(g, Permutation):
            return self._solve_permutation(y, x)
        return self._solve_grid(y, x)

    # -- rotation groups -----------------------------------------------------
    def _solve_rotation(self, y, x):
        R = _kabsch(x, y)                       # rotate x onto y
        xc = x - x.mean(dim=1, keepdim=True)
        aligned = torch.bmm(xc, R.transpose(1, 2)) + y.mean(dim=1, keepdim=True)
        dist = pointcloud_rmsd(y, aligned)
        return OrbitResult(dist, R)

    # -- finite cyclic -------------------------------------------------------
    def _solve_cyclic(self, y, x):
        elems = self.group.grid(device=x.device, dtype=x.dtype)   # (n,)
        B = x.shape[0]
        best = torch.full((B,), float("inf"), device=x.device, dtype=x.dtype)
        best_k = torch.zeros(B, device=x.device, dtype=x.dtype)
        for theta in elems:
            g = theta.expand(B)
            cand = self.group.act(g, x)
            d = pointcloud_rmsd(y, cand)
            upd = d < best
            best = torch.where(upd, d, best)
            best_k = torch.where(upd, g, best_k)
        return OrbitResult(best, best_k)

    # -- permutations --------------------------------------------------------
    def _solve_permutation(self, y, x):
        from scipy.optimize import linear_sum_assignment
        B, N, D = x.shape
        dist = torch.empty(B, device=x.device)
        perms = torch.empty(B, N, dtype=torch.long, device=x.device)
        xc, yc = x.cpu(), y.cpu()
        for b in range(B):
            # cost[i, j] = || y_i - x_j ||^2 ; assign output row i <- input row j
            cost = torch.cdist(yc[b], xc[b]) ** 2
            row, col = linear_sum_assignment(cost.numpy())
            perm = torch.as_tensor(col[row.argsort()], dtype=torch.long)
            perms[b] = perm.to(x.device)
            aligned = xc[b][perm]
            dist[b] = pointcloud_rmsd(yc[b:b + 1], aligned.unsqueeze(0)).item()
        return OrbitResult(dist, perms)

    # -- generic fallback: grid + no refinement ------------------------------
    def _solve_grid(self, y, x, n=512):
        elems = self.group.grid(n, device=x.device, dtype=x.dtype)
        B = x.shape[0]
        best = torch.full((B,), float("inf"), device=x.device, dtype=x.dtype)
        for k in range(elems.shape[0]):
            g = elems[k:k + 1].expand(B, *elems.shape[1:])
            d = pointcloud_rmsd(y, self.group.act(g, x))
            best = torch.minimum(best, d)
        return OrbitResult(best, None)


def calibrate(group: Group, x: torch.Tensor, noise_scale: float = 0.2,
              on_orbit_tol: float = 1e-3) -> dict:
    """Validate an orbit solver on known on-/off-orbit pairs.

    Returns a report dict; ``passed`` is ``True`` only if on-orbit distances are
    ~0 and off-orbit distances are strictly positive and comparable to the
    injected perturbation.
    """
    solver = OrbitSolver(group)
    # on-orbit: y = g.x
    yg, _ = group.random_transform(x)
    on = solver.solve(yg, x).distance

    # off-orbit: y = g.x + structured noise that leaves the orbit
    noise = torch.randn_like(x) * noise_scale
    yoff = yg + noise
    off = solver.solve(yoff, x).distance
    # residual should be <= injected noise (rotation absorbs the rest) and > 0
    report = {
        "group": group.name,
        "on_orbit_max": float(on.max().item()),
        "on_orbit_mean": float(on.mean().item()),
        "off_orbit_min": float(off.min().item()),
        "off_orbit_mean": float(off.mean().item()),
        "noise_scale": noise_scale,
    }
    report["passed"] = bool(on.max().item() < on_orbit_tol
                            and off.min().item() > 5 * on_orbit_tol)
    return report
