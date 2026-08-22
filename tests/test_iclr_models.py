"""Tests for the backbones and the PCA sign frames.

These lock in the symmetry properties the experiments depend on.  Two of them
exist specifically because a violation silently invalidated a whole experiment
once already.
"""
import itertools

import pytest
import torch

from stabench.groups import SO3, Yaw
from stabench.methods import PCABoltzmannFrame, PCAFiniteFrame
from stabench.methods.pca_frames import pca_axes
from stabench.metrics import (expected_sample_orbit_defect, pose_entropy,
                              valid_coverage)
from stabench.models import (CoordinateEnergyModel, CoordinateInteractionModel,
                             InvariantEnergyModel, InvariantPointEncoder,
                             PointEncoder, count_parameters)


def _mol(b=4, n=16, seed=0, scale=1.6):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(b, n, 3, generator=g) * scale,
            torch.randint(1, 9, (n,), generator=g))


def _rot(seed=0):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(3, 3, generator=g))
    return Q * torch.sign(torch.det(Q))


def _force(model, x, z, create_graph=False):
    x = x.clone().requires_grad_(True)
    e = model(x, z)
    (g,) = torch.autograd.grad(e.sum(), x, create_graph=create_graph)
    return -g


# ------------------------------------------------------- interaction backbone
def test_per_atom_backbone_cannot_represent_interatomic_forces():
    """Documents why the per-atom backbone was replaced.

    ``E = sum_i phi(z_i, x_i)`` makes the force on atom i a function of x_i
    alone, so moving every *other* atom cannot change it.  A model with this
    property cannot learn a force field, and trained on SPICE it sat exactly at
    the predict-zero baseline."""
    x, z = _mol()
    m = CoordinateEnergyModel(hidden=64, depth=2)
    f0 = _force(m, x, z)
    x2 = x.clone()
    x2[:, 5:] += 0.7                      # move all atoms except 0..4
    f1 = _force(m, x2, z)
    assert float((f1[:, 0] - f0[:, 0]).abs().max()) < 1e-3


def test_interaction_backbone_forces_depend_on_other_atoms():
    x, z = _mol()
    m = CoordinateInteractionModel(hidden=96)
    f0 = _force(m, x, z)
    x2 = x.clone()
    x2[:, 5:] += 0.7
    f1 = _force(m, x2, z)
    assert float((f1[:, 0] - f0[:, 0]).abs().max()) > 1e-2


def test_interaction_backbone_is_rotation_sensitive_but_perm_and_trans_invariant():
    """All three properties are required: rotation-sensitivity is what makes the
    canonicalizer necessary, and the other two are correct physics."""
    x, z = _mol()
    m = CoordinateInteractionModel(hidden=64)
    Q = _rot(1)
    assert float((m(x, z) - m(x @ Q.T, z)).abs().max()) > 1e-3      # sensitive
    perm = torch.randperm(x.shape[1], generator=torch.Generator().manual_seed(2))
    assert float((m(x, z) - m(x[:, perm], z[perm])).abs().max()) < 1e-4
    assert float((m(x, z) - m(x + 3.0, z)).abs().max()) < 1e-4


def test_interaction_backbone_supports_double_backward():
    """Training on forces needs a second derivative."""
    x, z = _mol()
    m = CoordinateInteractionModel(hidden=48)
    f = _force(m, x, z, create_graph=True)
    grads = torch.autograd.grad(f.pow(2).sum(), list(m.parameters()),
                                allow_unused=True)
    assert any(g is not None for g in grads)
    assert all(torch.isfinite(g).all() for g in grads if g is not None)


# ---------------------------------------------------------- invariant backbone
def test_invariant_backbone_is_exactly_e3_invariant():
    x, z = _mol()
    m = InvariantEnergyModel(hidden=48)
    Q = _rot(3)
    for y in (x @ Q.T, x + 2.5, x * torch.tensor([1.0, 1.0, -1.0])):
        assert float((m(x, z) - m(y, z)).abs().max()) < 1e-4


def test_invariant_backbone_forces_are_equivariant():
    """An invariant energy must give an equivariant force: F(Qx) = Q F(x)."""
    x, z = _mol()
    m = InvariantEnergyModel(hidden=48)
    Q = _rot(4)
    f1 = _force(m, x, z)
    f2 = _force(m, x @ Q.T, z)
    assert float((f2 - f1 @ Q.T).abs().max()) < 1e-4


def test_invariant_backbone_supports_double_backward():
    """Guards a real bug: ``torch.cdist`` has no second derivative, which made
    the invariant baseline the only method that could not train on forces."""
    x, z = _mol()
    m = InvariantEnergyModel(hidden=48)
    f = _force(m, x, z, create_graph=True)
    grads = torch.autograd.grad(f.pow(2).sum(), list(m.parameters()),
                                allow_unused=True)
    assert all(torch.isfinite(g).all() for g in grads if g is not None)


def test_point_encoders_have_the_intended_yaw_behaviour():
    g = Yaw()
    x, _ = _mol(n=64)
    a = torch.full((x.shape[0],), 1.2)
    assert float((PointEncoder()(x) - PointEncoder()(g.act(a, x))).abs().max()) > 1e-4
    ipe = InvariantPointEncoder()
    assert float((ipe(x) - ipe(g.act(a, x))).abs().max()) < 1e-5


def test_models_are_small_enough_for_the_gpu_ceiling():
    for m in (CoordinateInteractionModel(), InvariantEnergyModel(),
              PointEncoder(), InvariantPointEncoder()):
        assert count_parameters(m) < 500_000


# ------------------------------------------------------------- PCA sign frames
def test_pca_axes_returns_a_proper_rotation():
    """`eigh` fixes eigenvector signs arbitrarily, so det(V) can be -1.  Left
    uncorrected every sign variant would be a reflection, not a rotation --
    valid_coverage collapsed to 1/3 and the per-sample orbit defect was large."""
    x, _ = _mol(b=8, n=40, seed=5)
    V, e, m3 = pca_axes(x)
    assert torch.allclose(torch.det(V), torch.ones(x.shape[0]), atol=1e-4)
    assert bool((e[:, 0] >= e[:, 1]).all() and (e[:, 1] >= e[:, 2]).all())
    assert m3.shape == (x.shape[0], 3)
    assert bool((m3.abs() <= 1.0 + 1e-6).all())


def test_pca_finite_frame_poses_are_all_proper_rotations():
    out = PCAFiniteFrame(4)(_mol(b=6, n=30, seed=6)[0])
    F = out.finite_frame.reshape(-1, 3, 3)
    assert torch.allclose(torch.det(F), torch.ones(F.shape[0]), atol=1e-4)
    I = torch.eye(3).expand_as(F)
    assert float((torch.bmm(F.transpose(-1, -2), F) - I).abs().max()) < 1e-4
    assert float(valid_coverage(out.finite_frame, SO3()).min()) == pytest.approx(1.0)


def test_pca_frames_work_for_any_atom_count():
    """Reference-based frames cannot be built across SPICE, where atom counts
    vary; these must handle every molecule size."""
    for n in (4, 7, 23, 61):
        x, _ = _mol(b=2, n=n, seed=n)
        assert PCAFiniteFrame(4)(x).canonical.shape == (2, n, 3)
        assert PCABoltzmannFrame(0.1)(x).canonical.shape == (2, n, 3)


def test_pca_finite_frame_has_exactly_four_admissible_poses():
    """The PCA sign ambiguity admits 2^3 sign patterns of which 4 have det=+1."""
    assert len([s for s in itertools.product((1, -1), repeat=3)
                if s[0] * s[1] * s[2] > 0]) == 4
    assert PCAFiniteFrame(4)(_mol()[0]).finite_frame.shape[1] == 4
    assert PCAFiniteFrame(2)(_mol()[0]).finite_frame.shape[1] == 2


def test_boltzmann_frame_becomes_uniform_exactly_on_the_sign_stratum():
    """The predicted mechanism, and it follows from the construction rather than
    from any fitting: when the cubic moments vanish the four poses are
    indistinguishable, so entropy rises to log(4)."""
    g = torch.Generator().manual_seed(7)
    base = torch.randn(1, 2000, 3, generator=g) * torch.tensor([3.0, 2.0, 1.0])
    sym = torch.cat([base, -base], dim=1)        # all odd moments exactly zero
    out = PCABoltzmannFrame(eps=0.05)(sym)
    assert float(out.diagnostics["min_abs_moment"]) < 1e-6
    assert float(pose_entropy(out.pose_weights)) == pytest.approx(
        float(torch.log(torch.tensor(4.0))), abs=1e-4)
    assert float(out.pose_weights.max()) == pytest.approx(0.25, abs=1e-4)


def test_boltzmann_frame_concentrates_away_from_the_stratum():
    g = torch.Generator().manual_seed(8)
    x = torch.randn(1, 2000, 3, generator=g) * torch.tensor([3.0, 2.0, 1.0])
    for a in range(3):
        x[..., a] = x[..., a] + 1.5 * torch.relu(x[..., a])
    out = PCABoltzmannFrame(eps=0.05)(x)
    assert float(out.diagnostics["min_abs_moment"]) > 0.05
    assert float(pose_entropy(out.pose_weights)) < 0.2
    assert float(out.pose_weights.max()) > 0.9


def test_boltzmann_frame_temperature_controls_concentration():
    x, _ = _mol(b=1, n=400, seed=9)
    ents = [float(pose_entropy(PCABoltzmannFrame(eps=e)(x).pose_weights))
            for e in (0.01, 0.1, 1.0)]
    assert ents[0] <= ents[1] <= ents[2]


def test_pca_frame_per_sample_orbit_fidelity_is_zero_but_mean_blurs():
    """The B.1 distinction: every supported pose is a genuine rotation, so the
    per-sample orbit defect vanishes, while the mean over poses need not lie on
    the orbit at all."""
    x, _ = _mol(b=4, n=50, seed=10)
    xc = x - x.mean(dim=1, keepdim=True)
    out = PCABoltzmannFrame(0.1)(x)
    d = expected_sample_orbit_defect(out.pose_samples, out.pose_weights, xc, SO3())
    assert float(d["expected_sample_orbit_defect"].max()) < 1e-4
    assert float(d["mean_blur_orbit_defect"].max()) > 1e-2


def test_pca_finite_frame_average_is_rotation_invariant():
    x, _ = _mol(b=3, n=60, seed=11)
    Q = _rot(12)
    a = PCAFiniteFrame(4)(x).canonical
    b = PCAFiniteFrame(4)(x @ Q.T).canonical
    assert float((a - b).abs().max()) < 1e-3
