"""Tests for the yaw and molecular degeneracy scores (plan §4.2, §4.3, §12)."""
import math

import numpy as np
import pytest
import torch

from stabench.metrics.degeneracy import (horizontal_covariance, pca3_gaps,
                                         pca3_s_pca, yaw_eigengap_normalized,
                                         yaw_eigenvalues, yaw_joint_degeneracy,
                                         yaw_sign_moment_normalized)


def _disc(n=2000, seed=0):
    g = torch.Generator().manual_seed(seed)
    th = torch.rand(1, n, generator=g) * 2 * math.pi
    r = torch.rand(1, n, generator=g).sqrt()
    return torch.stack([r * th.cos(), r * th.sin(),
                        torch.rand(1, n, generator=g) * 0.1], dim=-1)


def _bar(n=2000, aspect=8.0, seed=0):
    x = _disc(n, seed).clone()
    x[..., 0] *= aspect
    return x


def _yaw(x, angle):
    c, s = math.cos(angle), math.sin(angle)
    R = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return x @ R.T


def test_syaw_is_near_zero_for_isotropic_and_near_one_for_elongated():
    assert yaw_eigengap_normalized(_disc()).item() < 0.1
    assert yaw_eigengap_normalized(_bar(aspect=12)).item() > 0.9


def test_syaw_is_invariant_to_the_group_it_measures_degeneracy_for():
    """A degeneracy score must be yaw-invariant, else conditioning on it would
    leak the very nuisance being canonicalized."""
    x = _bar()
    base = yaw_eigengap_normalized(x)
    for a in (0.1, 0.7, 1.9, 3.0, -2.2):
        assert torch.allclose(base, yaw_eigengap_normalized(_yaw(x, a)), atol=1e-5)


def test_syaw_is_scale_and_translation_invariant():
    """Required for the plan's §21 controls: the score must not be a proxy for
    object size or sensor range."""
    x = _bar()
    base = yaw_eigengap_normalized(x)
    assert torch.allclose(base, yaw_eigengap_normalized(x * 25.0), atol=1e-5)
    assert torch.allclose(base, yaw_eigengap_normalized(x + 100.0), atol=1e-5)


def test_syaw_ignores_the_vertical_axis():
    """Yaw canonicalization only sees the horizontal plane, so stretching z
    must not change s_yaw."""
    x = _bar()
    y = x.clone()
    y[..., 2] *= 50.0
    assert torch.allclose(yaw_eigengap_normalized(x),
                          yaw_eigengap_normalized(y), atol=1e-5)


def test_syaw_is_bounded_and_monotone_in_aspect_ratio():
    vals = [yaw_eigengap_normalized(_bar(aspect=a)).item()
            for a in (1.0, 1.5, 2.5, 5.0, 10.0)]
    assert all(0.0 <= v <= 1.0 for v in vals)
    assert vals == sorted(vals)


def test_yaw_eigenvalues_are_ordered_and_match_the_covariance():
    x = _bar()
    e = yaw_eigenvalues(x)
    assert e[0, 0] >= e[0, 1]
    C = horizontal_covariance(x)
    assert e.sum().item() == pytest.approx(torch.diagonal(C, dim1=-2, dim2=-1).sum().item(),
                                           rel=1e-4)


def test_sign_moment_vanishes_for_a_symmetric_object_and_not_for_a_skewed_one():
    """The 180-degree sign rule has its own singular set; this score must detect
    it (plan §4.3)."""
    sym = _bar(n=4000)
    skew = sym.clone()
    skew[..., 0] = skew[..., 0] + 1.5 * torch.relu(skew[..., 0])
    assert yaw_sign_moment_normalized(sym).item() < 0.1
    assert yaw_sign_moment_normalized(skew).item() > 0.3


def test_sign_moment_is_yaw_invariant():
    skew = _bar(n=4000).clone()
    skew[..., 0] = skew[..., 0] + 1.5 * torch.relu(skew[..., 0])
    base = yaw_sign_moment_normalized(skew)
    assert torch.allclose(base, yaw_sign_moment_normalized(_yaw(skew, 1.1)), atol=1e-4)


def test_joint_degeneracy_is_the_minimum_of_both_channels():
    x = _bar(n=4000)
    j = yaw_joint_degeneracy(x)
    assert torch.allclose(j, torch.minimum(yaw_eigengap_normalized(x),
                                           yaw_sign_moment_normalized(x)))


def test_pca3_sphere_is_degenerate_and_triaxial_is_not():
    g = torch.Generator().manual_seed(0)
    sphere = torch.randn(4, 3000, 3, generator=g)
    assert pca3_s_pca(sphere).max().item() < 0.12
    tri = sphere.clone()
    tri[..., 0] *= 6
    tri[..., 1] *= 2.5
    assert pca3_s_pca(tri).min().item() > 0.3


def test_pca3_is_rotation_invariant():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(3, 1500, 3, generator=g)
    x[..., 0] *= 4
    Q, _ = torch.linalg.qr(torch.randn(3, 3, generator=g))
    assert torch.allclose(pca3_s_pca(x), pca3_s_pca(x @ Q.T), atol=1e-4)


def test_pca3_collinear_molecule_has_s23_exactly_zero():
    """A linear molecule has lambda_2 = lambda_3 = 0, so s_23 vanishes exactly.
    Such a configuration has an exact O(2) stabiliser and must be
    distinguishable from a merely near-degenerate one -- the SPICE population
    analysis relies on this."""
    line = torch.zeros(1, 5, 3)
    line[0, :, 0] = torch.linspace(-2, 2, 5)
    g = pca3_gaps(line)
    assert g["s_23"].item() == pytest.approx(0.0, abs=1e-6)
    assert g["s_12"].item() == pytest.approx(1.0, abs=1e-6)
    assert g["eigenvalues"][0, 1].item() == pytest.approx(0.0, abs=1e-10)


def test_pca3_planar_molecule_is_not_reported_as_gap_degenerate():
    """Planar (lambda_3 = 0, lambda_2 > 0) gives s_23 = 1, NOT 0: flatness is
    not eigenvalue degeneracy.  Confusing the two would badly misclassify a
    large fraction of real molecules."""
    g = torch.Generator().manual_seed(2)
    flat = torch.randn(1, 400, 3, generator=g)
    flat[..., 2] = 0.0
    out = pca3_gaps(flat)
    assert out["s_23"].item() > 0.9


def test_pca3_mass_weighting_runs_and_stays_rotation_invariant():
    g = torch.Generator().manual_seed(3)
    x = torch.randn(2, 300, 3, generator=g)
    x[..., 0] *= 3
    w = torch.rand(2, 300, generator=g) + 0.5
    a = pca3_gaps(x, w)["s_pca"]
    Q, _ = torch.linalg.qr(torch.randn(3, 3, generator=g))
    b = pca3_gaps(x @ Q.T, w)["s_pca"]
    assert torch.allclose(a, b, atol=1e-4)


def test_pca3_returns_every_documented_field():
    out = pca3_gaps(torch.randn(2, 100, 3))
    assert {"s_12", "s_23", "s_pca", "eigenvalues", "orientation_score",
            "orientation_scores_all", "s_joint"} <= set(out)
    assert out["eigenvalues"].shape == (2, 3)
    # eigenvalues must come back descending
    ev = out["eigenvalues"]
    assert bool((ev[:, 0] >= ev[:, 1]).all() and (ev[:, 1] >= ev[:, 2]).all())


def test_scores_are_in_unit_interval_on_random_input():
    g = torch.Generator().manual_seed(4)
    x = torch.randn(16, 200, 3, generator=g) * torch.rand(16, 1, 3, generator=g)
    for v in (yaw_eigengap_normalized(x), yaw_sign_moment_normalized(x),
              pca3_s_pca(x)):
        assert bool(((v >= 0) & (v <= 1)).all())
