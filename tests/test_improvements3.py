"""Tests for the final improvement round (unified sensitivity column, Boltzmann
temperature frontier, H1 multi-threshold frontier)."""
import numpy as np
import torch
import pytest

from stabench.groups import SO3
from stabench.datasets import so3_cloud
from stabench.datasets.symmetric_solids import symmetric_solid
from stabench.methods import BoltzmannFrame, FiniteFrame, PCAFrameSO3
from stabench.eval import evaluate_method
from stabench.metrics import symmetry_mass, mode_recall_precision


def test_unified_sensitivity_present_for_all_method_types():
    """Every method — deterministic or grid-based — gets a comparable unified
    sensitivity with median/p95/p99 (rec #1)."""
    g = SO3()
    x, _ = so3_cloud(4, 128, eig_gap=0.2, orient=1.0)
    ref, _ = so3_cloud(1, 128, eig_gap=0.4, orient=1.0)
    for m in (PCAFrameSO3(), BoltzmannFrame(g, ref[0], grid_size=32),
              FiniteFrame(g, ref[0], k=3, grid_size=32)):
        r = evaluate_method(m, g, x, do_jacobian=False, do_adversarial=False,
                            do_distributional=False)
        us = r["unified_sensitivity"]
        assert all(k in us for k in ("median", "p95", "p99", "max"))
        assert np.isfinite(us["p95"]) and us["p95"] >= 0


def test_boltzmann_temperature_frontier_monotone():
    """Lower Boltzmann temperature concentrates mass on valid modes; the uniform
    limit (huge eps) has near-zero symmetry mass (rec #4)."""
    g = SO3()
    x, R_gt, x0, G = symmetric_solid("cube", batch=3)
    equiv = torch.einsum("bij,kjl->bkil", R_gt, G)
    grid = 512
    cold = BoltzmannFrame(g, x0, eps=0.02, grid_size=grid, metric="chamfer")(x)
    hot = BoltzmannFrame(g, x0, eps=1e6, grid_size=grid, metric="chamfer")(x)
    sm_cold = symmetry_mass(cold.pose_samples, cold.pose_weights, g, equiv, tol=0.35).mean()
    sm_hot = symmetry_mass(hot.pose_samples, hot.pose_weights, g, equiv, tol=0.35).mean()
    assert sm_cold > sm_hot
    assert sm_hot < 0.2


def test_ideal_stabilizer_distribution_full_recall():
    """The ideal distribution (uniform on the true stabilizer modes) has recall
    and symmetry mass ~1 — the frontier target."""
    g = SO3()
    x, R_gt, x0, G = symmetric_solid("tetrahedron", batch=3)
    equiv = torch.einsum("bij,kjl->bkil", R_gt, G)
    S = G.shape[0]
    w = torch.full((equiv.shape[0], S), 1.0 / S)
    rp = mode_recall_precision(equiv, w, equiv, g, tol=0.35)
    sm = symmetry_mass(equiv, w, g, equiv, tol=0.35)
    assert rp["recall"].mean() > 0.99 and sm.mean() > 0.99
