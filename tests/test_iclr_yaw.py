"""Tests for the Yaw group and the yaw canonicalization methods.

The properties asserted here are the ones the A1-A5 conclusions rest on:
the group really is SO(2) acting about the vertical axis, the hard selector is
genuinely invariant away from its singular set, the relaxed frame really does
collapse (and only on the channel it was asked to protect), and group averaging
really does buy invariance with information and compute.
"""
import math

import pytest
import torch

from stabench.groups import Yaw, YawCyclic, build_group
from stabench.methods import (YawGroupAveraging, YawIdentity, YawPCAHard,
                              YawRelaxedFrame)
from stabench.methods.yaw import GroupAveragedModel
from stabench.metrics import frame_rigidity
from stabench.metrics.degeneracy import (yaw_eigengap_normalized,
                                         yaw_sign_moment_normalized)


def _vehicle(b=3, n=800, aspect=2.4, skew=0.0, seed=0):
    """An elongated, optionally front-back asymmetric box of points."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, n, 3, generator=g) * torch.tensor([aspect, 0.95, 0.7])
    if skew:
        x[..., 0] = x[..., 0] + skew * torch.relu(x[..., 0])
    return x


# ------------------------------------------------------------------- group
def test_yaw_group_axioms():
    g = Yaw()
    x = _vehicle()
    a = g.sample(3, generator=torch.Generator().manual_seed(1))
    b = g.sample(3, generator=torch.Generator().manual_seed(2))
    assert torch.allclose(g.act(g.identity(3), x), x, atol=1e-6)
    assert torch.allclose(g.act(g.inverse(a), g.act(a, x)), x, atol=1e-4)
    assert torch.allclose(g.act(g.compose(a, b), x), g.act(a, g.act(b, x)),
                          atol=1e-4)


def test_yaw_action_leaves_z_untouched_and_preserves_xy_radius():
    """The defining property: gravity fixes roll and pitch, so the group must
    act only in the horizontal plane."""
    g = Yaw()
    x = _vehicle()
    y = g.act(g.sample(3, generator=torch.Generator().manual_seed(3)), x)
    assert torch.allclose(y[..., 2], x[..., 2], atol=0)
    assert torch.allclose(y[..., :2].norm(dim=-1), x[..., :2].norm(dim=-1),
                          atol=1e-5)


def test_yaw_matrix_agrees_with_the_action_and_is_a_rotation():
    g = Yaw()
    x = _vehicle()
    a = g.sample(3, generator=torch.Generator().manual_seed(4))
    R = g.matrix(a)
    assert torch.allclose(torch.bmm(x, R.transpose(-1, -2)), g.act(a, x), atol=1e-5)
    assert torch.allclose(torch.det(R), torch.ones(3), atol=1e-5)
    I = torch.eye(3).expand(3, 3, 3)
    assert torch.allclose(torch.bmm(R, R.transpose(-1, -2)), I, atol=1e-5)


def test_yaw_distance_is_the_wrapped_angle():
    g = Yaw()
    a = torch.tensor([0.0, 3.0])
    b = torch.tensor([0.1, -3.0])
    d = g.distance(a, b)
    assert d[0] == pytest.approx(0.1, abs=1e-6)
    # 3.0 and -3.0 are close the short way round, not 6 radians apart
    assert d[1] == pytest.approx(2 * math.pi - 6.0, abs=1e-5)


def test_yaw_cyclic_grid_is_exact_and_validates():
    c = YawCyclic(4)
    grid = c.grid()
    assert grid.shape == (4,)
    assert bool(c.validate(grid).all())
    assert not bool(c.validate(torch.tensor([0.3])).any())
    assert c.has_dense_grid


def test_build_group_resolves_yaw_names():
    assert build_group("Yaw").name == "Yaw"
    assert build_group("YawC2").name == "YawC2"
    assert build_group("YawC6").n == 6


def test_yaw_point_dim_is_three():
    """It must not be confused with planar SO(2): the vertical extent carries
    identity information that a 2D projection would discard."""
    assert Yaw().point_dim == 3


# ------------------------------------------------------------ hard selector
def test_hard_pca_is_invariant_away_from_its_singular_set():
    g, m = Yaw(), YawPCAHard()
    x = _vehicle(skew=0.5)
    base = m(x).canonical
    for a in (0.2, 1.3, -2.7, 3.0):
        rot = g.act(torch.full((x.shape[0],), a), x)
        assert (m(rot).canonical - base).flatten(1).norm(dim=1).max() < 1e-3


def test_hard_pca_frame_is_a_rotation():
    out = YawPCAHard()(_vehicle(skew=0.5))
    assert torch.allclose(torch.det(out.frame),
                          torch.ones(out.frame.shape[0]), atol=1e-5)


def test_hard_pca_records_both_singular_statistics_and_the_raw_angle():
    """The plan requires the raw pre-wrap angle and a statistic for the sign
    rule; without them a tear cannot be attributed to a mechanism."""
    out = YawPCAHard()(_vehicle(skew=0.5))
    assert {"theta_raw_unwrapped", "theta_oriented", "third_moment",
            "horizontal_eigenvalues", "axis"} <= set(out.raw)
    assert {"s_yaw", "sign_flipped", "abs_third_moment"} <= set(out.diagnostics)


def test_hard_pca_sign_rule_flips_with_the_third_moment():
    """Mirroring the object along its long axis must flip the resolved sign --
    that is what makes the rule deterministic, and what makes it discontinuous
    where the moment vanishes."""
    m = YawPCAHard()
    x = _vehicle(skew=1.2)
    xm = x.clone()
    xm[..., 0] = -xm[..., 0]
    a = m(x).raw["third_moment"]
    b = m(xm).raw["third_moment"]
    assert bool((a.sign() != b.sign()).all())


def test_hard_pca_without_a_sign_rule_leaves_the_180_ambiguity():
    none = YawPCAHard(sign_rule="none")(_vehicle(skew=1.0))
    assert not bool(none.diagnostics["sign_flipped"].any())


def test_hard_pca_tears_at_the_sign_degenerate_set():
    """**On** the singular set the sign rule is undefined, so an arbitrarily
    small perturbation flips the resolved pose by ~180 degrees.

    The cloud is mirror-symmetrised so the third moment is exactly zero, which
    is what puts it on the stratum.  Note the contrast with a *finite sample*
    from a symmetric distribution: there the third moment is a small random
    number rather than zero, so infinitesimal noise does not flip it (see the
    next test).  This is why the real-data tearing in A3 is driven by the
    substantial frame-to-frame change in the visible point set under occlusion,
    not by infinitesimal sensor noise -- A2 (fixed small radius) and A3 (real
    consecutive observations) probe genuinely different regimes."""
    from stabench.groups.rotations import wrap_angle
    m = YawPCAHard()
    half = _vehicle(b=16, n=400, skew=0.0, seed=11)
    mirrored = half.clone()
    mirrored[..., 0] = -mirrored[..., 0]
    x = torch.cat([half, mirrored], dim=1)          # exact mirror symmetry
    assert float(yaw_sign_moment_normalized(x).max()) < 1e-5    # on the stratum
    t0 = m(x).pose
    worst = 0.0
    for i in range(24):
        g = torch.Generator().manual_seed(100 + i)
        d = torch.randn(x.shape, generator=g)
        d = d / d.flatten(1).norm(dim=1).view(-1, 1, 1) * 1e-3   # tiny
        t1 = m(x + d).pose
        worst = max(worst, float(torch.rad2deg(wrap_angle(t1 - t0).abs()).max()))
    assert worst > 90.0, f"expected a ~180 deg flip on the stratum, got {worst}"


def test_finite_sampling_keeps_a_symmetric_object_off_the_stratum():
    """A finite sample from a symmetric distribution has a third moment of order
    sqrt(N)*sigma, not zero, so it sits *near* rather than *on* the stratum and
    small perturbations do not flip it.  Documents why the tear needs either
    exact symmetry or a substantial change in the visible points."""
    from stabench.groups.rotations import wrap_angle
    m = YawPCAHard()
    x = _vehicle(b=32, n=800, skew=0.0, seed=12)
    t0 = m(x).pose
    worst = 0.0
    for i in range(12):
        g = torch.Generator().manual_seed(200 + i)
        d = torch.randn(x.shape, generator=g)
        d = d / d.flatten(1).norm(dim=1).view(-1, 1, 1) * 0.2
        worst = max(worst, float(torch.rad2deg(
            wrap_angle(m(x + d).pose - t0).abs()).max()))
    assert worst < 30.0


# ------------------------------------------------------------ relaxed frame
def test_relaxed_frame_collapses_on_its_chosen_channel_only():
    """The channel choice is load-bearing, not cosmetic: a real vehicle has a
    large eigengap and a near-zero third moment, so an eigengap-cutoff
    relaxation never activates and protects against nothing."""
    veh = _vehicle(b=2, skew=0.0, seed=7)
    assert float(yaw_eigengap_normalized(veh).mean()) > 0.5     # large eigengap
    assert float(yaw_sign_moment_normalized(veh).mean()) < 0.2  # tiny moment
    chi_eig = YawRelaxedFrame(t=0.3, channel="eigengap")(veh).diagnostics["collapse_factor"]
    chi_sign = YawRelaxedFrame(t=0.3, channel="sign")(veh).diagnostics["collapse_factor"]
    assert float(chi_eig.min()) > 0.99          # never activates
    assert float(chi_sign.max()) < 0.99         # engages


def test_relaxed_frame_rigidity_goes_to_zero_at_the_singular_set():
    """Sensitivity must always be read next to rigidity: a frame that collapsed
    has stopped estimating a pose."""
    x = _vehicle(b=2, skew=0.0, seed=8)
    out = YawRelaxedFrame(t=0.9, channel="sign")(x)     # cutoff well above score
    rig = frame_rigidity(out.frame)
    assert float(out.diagnostics["collapse_factor"].max()) < 1e-6
    assert float(rig["sigma_min"].max()) < 1e-6
    assert float(rig["abs_det"].max()) < 1e-6
    assert float(rig["orthogonality_defect"].min()) > 0.5    # far from orthogonal


def test_relaxed_frame_is_exact_away_from_the_singular_set():
    x = _vehicle(b=2, skew=1.5, seed=9)
    out = YawRelaxedFrame(t=1e-4, channel="joint")(x)
    rig = frame_rigidity(out.frame)
    assert float(out.diagnostics["collapse_factor"].min()) > 0.99
    assert float(rig["sigma_min"].min()) > 0.99
    assert float(rig["orthogonality_defect"].max()) < 1e-3


def test_relaxed_frame_rejects_an_unknown_channel():
    with pytest.raises(AssertionError):
        YawRelaxedFrame(channel="nonsense")


def test_relaxed_joint_channel_is_the_minimum_of_both():
    x = _vehicle(b=4, skew=0.3, seed=10)
    j = YawRelaxedFrame(channel="joint")(x).diagnostics["cutoff_channel_score"]
    e = YawRelaxedFrame(channel="eigengap")(x).diagnostics["cutoff_channel_score"]
    s = YawRelaxedFrame(channel="sign")(x).diagnostics["cutoff_channel_score"]
    assert torch.allclose(j, torch.minimum(e, s), atol=1e-6)


# ------------------------------------------------------------ averaging
def test_coordinate_group_averaging_is_invariant_but_destroys_identity():
    """Retained as the extreme Pareto corner: perfect invariance and stability,
    zero information."""
    g, m = Yaw(), YawGroupAveraging(48)
    x = _vehicle()
    base = m(x).canonical
    rot = g.act(torch.full((x.shape[0],), 1.1), x)
    assert (m(rot).canonical - base).flatten(1).norm(dim=1).max() < 1e-3
    assert float(base[..., :2].std()) < 0.02 * float(x[..., :2].std())


def test_coordinate_group_averaging_reports_its_compute():
    out = YawGroupAveraging(24)(_vehicle())
    assert float(out.diagnostics["n_group_evals"][0]) == 24


def test_feature_averaging_is_invariant_and_preserves_information():
    """The usable form of §2G: averaging the model, not the coordinates."""
    class Toy(torch.nn.Module):
        def forward(self, x):
            return x[..., 0].abs().mean(dim=-1, keepdim=True) * 3.0

    g = Yaw()
    x = _vehicle()
    y = _vehicle(aspect=0.6, seed=5)
    avg = GroupAveragedModel(Toy(), g, grid_size=48)
    rot = g.act(torch.full((x.shape[0],), 1.1), x)
    assert (avg(x) - avg(rot)).abs().max() < 1e-2
    # different objects must still give different answers
    assert abs(float(avg(x).mean()) - float(avg(y).mean())) > 0.5


def test_feature_averaging_invariance_improves_with_grid_size():
    """The accuracy-versus-compute curve the plan asks for."""
    class Toy(torch.nn.Module):
        def forward(self, x):
            return x[..., 0].abs().mean(dim=-1, keepdim=True)

    g = Yaw()
    x = _vehicle()
    rot = g.act(torch.full((x.shape[0],), 0.9), x)
    defects = []
    for K in (4, 12, 48):
        m = GroupAveragedModel(Toy(), g, grid_size=K)
        defects.append(float((m(x) - m(rot)).abs().max()))
        assert m.n_group_evals == K
    assert defects[0] > defects[1] > defects[2]


def test_identity_method_is_stable_but_not_invariant():
    g = Yaw()
    x = _vehicle()
    m = YawIdentity()
    base = m(x).canonical
    rot = g.act(torch.full((x.shape[0],), 1.0), x)
    assert (m(rot).canonical - base).flatten(1).norm(dim=1).max() > 1.0
