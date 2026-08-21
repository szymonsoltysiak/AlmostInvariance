"""Tests for the second improvement round (H1 envelope, unified sensitivity,
uniform-baseline distinction, polar-decomposition jump, force diagnostic)."""
import numpy as np
import torch
import pytest

from stabench.groups import SO3
from stabench.datasets import so3_cloud, prism_morph
from stabench.methods import BoltzmannFrame, PCAFrameSO3, SO3RelaxedFrame, as_canonical_fn
from stabench.metrics import robust_object_sensitivity, symmetry_mass
from stabench.groups.rotations import project_to_so3, geodesic_angle


def test_robust_object_sensitivity_finite_and_nonneg():
    g = SO3()
    x, _ = so3_cloud(4, 128, eig_gap=0.1, orient=1.0)
    ref, _ = so3_cloud(1, 128, eig_gap=0.4, orient=1.0)
    # works for a non-differentiable grid method (Boltzmann) without erroring
    s = robust_object_sensitivity(as_canonical_fn(BoltzmannFrame(g, ref[0], grid_size=32), g),
                                  x, r=1e-2, restarts=6)
    assert torch.all(torch.isfinite(s["per_example"])) and s["mean"] >= 0


def test_uniform_vs_concentrated_symmetry_mass():
    """A uniform pose distribution can have high recall but near-zero symmetry
    mass; a concentrated one puts mass on the equivalent poses (crit §3)."""
    from stabench.datasets.symmetric_solids import symmetric_solid, octahedral_group
    g = SO3()
    x, R_gt, x0, G = symmetric_solid("cube", batch=3)
    equiv = torch.einsum("bij,kjl->bkil", R_gt, G)
    uniform = BoltzmannFrame(g, x0, eps=1e6, grid_size=400, metric="chamfer")(x)
    concentrated = BoltzmannFrame(g, x0, eps=0.02, grid_size=400, metric="chamfer")(x)
    m_uni = symmetry_mass(uniform.pose_samples, uniform.pose_weights, g, equiv, tol=0.35)
    m_con = symmetry_mass(concentrated.pose_samples, concentrated.pose_weights, g, equiv, tol=0.35)
    assert m_uni.mean() < m_con.mean()          # uniform spreads mass off the modes
    assert m_uni.mean() < 0.2                    # and very little lands on modes


def test_polar_projection_reveals_hidden_jump():
    """The relaxed frame is smooth across the prism symmetry, but projecting it
    back to SO(3) makes the pose jump reappear (crit temporal §)."""
    seq, _ = prism_morph(steps=200, generator=torch.Generator().manual_seed(0))
    F = SO3RelaxedFrame(0.05)(seq).frame
    raw_vel = (F[1:] - F[:-1]).reshape(F.shape[0] - 1, -1).norm(dim=-1)
    R = project_to_so3(F)
    polar_vel = torch.rad2deg(geodesic_angle(R[1:], R[:-1]))
    assert raw_vel.max() < 1.0                    # raw relaxed frame is smooth
    assert polar_vel.max() > 90.0                 # projected frame jumps ~180 deg


def test_h1_envelope_floor_positive_at_moderate_budget():
    """At a moderate sensitivity budget no config drives Inv+Orb to ~0."""
    from stabench.experiments.h1_envelope import _configs, _worst_sensitivity
    from stabench.metrics import invariance_defect, orbit_defect
    g = SO3()
    x, _ = so3_cloud(24, 128, eig_gap=0.1, orient=1.0)
    ref, _ = so3_cloud(1, 128, eig_gap=0.4, orient=1.0)
    gen = torch.Generator().manual_seed(0)
    best_at_L10 = float("inf")
    for name, m in _configs(g, ref[0], quick=True):
        if name == "hard-pca":
            continue                              # the high-sensitivity escape
        canon = as_canonical_fn(m, g)
        sens = _worst_sensitivity(canon, x, gen)
        if sens <= 10.0:
            io = invariance_defect(canon, x, g)["mean"] + orbit_defect(canon, x, g)["mean"]
            best_at_L10 = min(best_at_L10, io)
    assert best_at_L10 > 1e-2                      # positive floor below hard's budget
