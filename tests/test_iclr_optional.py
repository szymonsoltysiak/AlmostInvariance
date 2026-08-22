"""Tests for the optional experiments' components (plan §18, §19).

Two of these encode measurements that determined the experimental design, so
they are worth locking in: image rotation is not an exact group action on a
pixel grid (which is why C4 is used), and permuting a set is exact (which is
why no such floor appears there).
"""
import math

import numpy as np
import pytest
import torch

from stabench.methods import (ImageC4Average, ImageC4Boltzmann, ImageC4Hard,
                              ImageFiniteFrame, ImageHardOrientation,
                              ImageIdentity, ImageRelaxedOrientation,
                              ImageRotationAveraging, c4_degeneracy, c4_scores,
                              rot90_batch, rotate_images)
from stabench.metrics import (image_orientation_angle, image_orientation_score,
                              pose_entropy, structure_tensor)
from stabench.models import (DeepSets, SetOrderSensitiveMLP, SetTransformer,
                             C4InvariantCNN, SmallCNN, count_parameters)


def _patch(b=4, size=96, kind="anisotropic", seed=0):
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, size),
                            torch.linspace(-1, 1, size), indexing="ij")
    if kind == "anisotropic":          # ramp: no rotational symmetry at all
        im = 0.5 + 0.35 * (xx + 0.5 * yy) + 0.02 * torch.randn(size, size, generator=g)
    elif kind == "stripes":            # 180-degree symmetric
        im = 0.5 + 0.2 * torch.sin(xx * 9)
    else:                              # isotropic noise
        im = 0.5 + 0.05 * torch.randn(size, size, generator=g)
    return im.clamp(0, 1).unsqueeze(0).unsqueeze(0).expand(b, 3, size, size).contiguous()


# ------------------------------------------------- image degeneracy score
def test_image_orientation_score_bounds_and_extremes():
    size = 64
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, size),
                            torch.linspace(-1, 1, size), indexing="ij")
    stripes = torch.sin(xx * 20).unsqueeze(0).unsqueeze(0).expand(1, 3, size, size)
    noise = torch.randn(1, 3, size, size)
    assert float(image_orientation_score(stripes)) > 0.95      # one direction
    assert float(image_orientation_score(noise)) < 0.15        # isotropic
    v = image_orientation_score(torch.rand(8, 3, 32, 32))
    assert bool(((v >= 0) & (v <= 1)).all())


def test_image_orientation_score_is_contrast_and_brightness_invariant():
    """It must measure coherence, not intensity: stain intensity varies wildly
    across tissue and would otherwise be mistaken for degeneracy."""
    x = _patch(kind="stripes")
    base = float(image_orientation_score(x)[0])
    for y in (x * 5, x + 3, x * 0.1):
        assert abs(float(image_orientation_score(y)[0]) - base) < 1e-3


def test_structure_tensor_is_symmetric_positive_semidefinite():
    J = structure_tensor(_patch())
    assert torch.allclose(J, J.transpose(-1, -2), atol=1e-5)
    assert bool((torch.linalg.eigvalsh(J) >= -1e-6).all())


def test_image_orientation_angle_is_defined_modulo_pi():
    """An eigenvector has no sign, so the orientation is a direction.  This is
    part of the singular structure, not a defect, and the canonicalizer inherits
    it."""
    size = 64
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, size),
                            torch.linspace(-1, 1, size), indexing="ij")
    a = 0.4
    pat = torch.sin((xx * math.cos(a) + yy * math.sin(a)) * 18)
    img = pat.unsqueeze(0).unsqueeze(0).expand(1, 3, size, size)
    meas = float(image_orientation_angle(img))
    diff = abs((meas - a) % math.pi)
    assert min(diff, math.pi - diff) < 0.15


# ------------------------------------------- the measurement behind using C4
def test_continuous_image_rotation_is_not_an_exact_group_action():
    """This is why C4 is the primary group for the image experiment.  A generic
    angle loses a large fraction of the image standard deviation to
    interpolation and corner cropping, so a continuous-rotation invariance
    number would be dominated by resampling rather than canonicalization."""
    x = _patch(size=96)
    t = torch.full((x.shape[0],), 0.4)
    rt = rotate_images(rotate_images(x, t), -t)
    err = float((rt - x).abs().mean())
    assert err > 0.05 * float(x.std())          # a real, large floor


def test_quarter_turn_rotation_is_exact():
    x = _patch(size=96)
    k = torch.tensor([0, 1, 2, 3])
    assert float((rot90_batch(rot90_batch(x, k), -k) - x).abs().max()) == 0.0


def test_permuting_a_set_is_exact_unlike_rotating_an_image():
    """The contrast that makes the permutation experiment cleaner than the image
    one: there is no resampling floor for S_n at all."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4, 32, 4, generator=g)
    perm = torch.randperm(32, generator=g)
    inv = torch.argsort(perm)
    assert float((x[:, perm][:, inv] - x).abs().max()) == 0.0


# ------------------------------------------------------------- C4 methods
def test_c4_hard_is_exactly_invariant_under_quarter_turns():
    """With the exact action there is no floor, so this must be exactly zero.
    An earlier version used rot90(x, -k) where the cyclic score shift requires
    +k, leaving a half-turn discrepancy on odd quarter turns."""
    m = ImageC4Hard()
    for kind in ("anisotropic", "isotropic"):
        x = _patch(kind=kind)
        base = m(x).canonical
        for q in (1, 2, 3):
            r = rot90_batch(x, torch.full((x.shape[0],), q))
            assert float((m(r).canonical - base).abs().max()) == 0.0


def test_c4_average_is_exactly_invariant():
    m = ImageC4Average()
    x = _patch()
    base = m(x).canonical
    r = rot90_batch(x, torch.ones(x.shape[0], dtype=torch.long))
    assert float((m(r).canonical - base).abs().max()) < 1e-6
    assert float(m(x).diagnostics["n_group_evals"][0]) == 4


def test_c4_degeneracy_orders_patches_sensibly():
    """A 4-fold asymmetric patch is far from the tie; a 180-degree symmetric one
    is close to it, since two of the four orientations score alike."""
    asym = float(c4_degeneracy(_patch(kind="anisotropic"))[0])
    sym = float(c4_degeneracy(_patch(kind="stripes"))[0])
    assert asym > sym
    v = c4_degeneracy(torch.rand(8, 3, 32, 32))
    assert bool(((v >= 0) & (v <= 1)).all())


def test_c4_scores_shift_cyclically_under_a_quarter_turn():
    """The property the canonical index derivation relies on."""
    x = _patch()
    s0 = c4_scores(x)
    s1 = c4_scores(rot90_batch(x, torch.ones(x.shape[0], dtype=torch.long)))
    assert torch.allclose(s1, s0.roll(-1, dims=-1), atol=1e-4)


def test_c4_boltzmann_entropy_rises_toward_the_tie():
    b = ImageC4Boltzmann(eps=0.05)
    asym, sym = _patch(kind="anisotropic"), _patch(kind="stripes")
    e_asym = float(pose_entropy(b(asym).pose_weights)[0])
    e_sym = float(pose_entropy(b(sym).pose_weights)[0])
    assert e_sym > e_asym
    assert e_sym <= math.log(4) + 1e-6


def test_continuous_relaxed_orientation_stops_rotating_near_isotropy():
    """Its cost is loss of invariance, not loss of rigidity -- a rotation of an
    image cannot collapse, so the trade shows up differently than for point
    clouds."""
    rel = ImageRelaxedOrientation(t=0.3)
    assert float(rel(_patch(kind="stripes")).diagnostics["collapse_factor"][0]) > 0.9
    assert float(rel(_patch(kind="isotropic")).diagnostics["collapse_factor"][0]) < 0.1


def test_image_averaging_blurs_and_preserves_the_mean():
    """Averaging rotated copies reduces contrast and preserves the mean.

    How much contrast survives depends strongly on the patch's own symmetry: a
    linear ramp is nearly antisymmetric about the centre, so averaging four
    quarter turns of it very nearly cancels.  The invariant claim is therefore
    that contrast is reduced but the output is not identically constant, not
    that some fixed fraction survives.
    """
    for kind in ("anisotropic", "isotropic"):
        x = _patch(kind=kind)
        for M in (ImageFiniteFrame(4), ImageRotationAveraging(8)):
            out = M(x).canonical
            assert out.shape == x.shape
            assert float(out.std()) < float(x.std())        # blurred
            assert float(out.std()) > 0.0                   # not constant
            assert abs(float(out.mean()) - float(x.mean())) < 0.05


def test_image_identity_is_a_noop():
    x = _patch()
    assert torch.equal(ImageIdentity()(x).canonical, x)


def test_hard_orientation_records_its_singular_statistic():
    out = ImageHardOrientation()(_patch())
    assert "coherence" in out.diagnostics
    assert "theta_raw_unwrapped" in out.raw


# -------------------------------------------------------------- backbones
def test_small_cnn_is_rotation_sensitive_in_its_representation():
    """Global average pooling would make the backbone already almost invariant,
    leaving canonicalization nothing to fix.  The flattened feature map must
    depend on orientation."""
    net = SmallCNN(width=16, n_blocks=3)
    net.eval()
    x = torch.rand(4, 3, 96, 96)
    with torch.no_grad():
        e0, e1 = net.embed(x), net.embed(torch.rot90(x, 1, dims=(-2, -1)))
    assert float((e1 - e0).norm() / e0.norm()) > 0.02


def test_c4_invariant_cnn_is_exactly_invariant():
    net = C4InvariantCNN(width=16, n_blocks=3)
    net.eval()
    x = torch.rand(4, 3, 96, 96)
    with torch.no_grad():
        for q in (1, 2, 3):
            assert float((net(x) - net(torch.rot90(x, q, dims=(-2, -1)))).abs().max()) < 1e-5
    assert net.n_group_evals == 4


def test_set_backbones_have_the_intended_permutation_behaviour():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(6, 32, 4, generator=g)
    perm = torch.randperm(32, generator=g)
    sens = SetOrderSensitiveMLP(n_items=32, hidden=64, depth=2)
    sens.eval()
    with torch.no_grad():
        assert float((sens(x) - sens(x[:, perm])).abs().max()) > 1e-3
    for M in (DeepSets(hidden=64, depth=2), SetTransformer(d_model=32, n_layers=1)):
        M.eval()
        with torch.no_grad():
            assert float((M(x) - M(x[:, perm])).abs().max()) < 1e-4


def test_optional_models_stay_small():
    for m in (SmallCNN(width=24), C4InvariantCNN(width=24),
              SetOrderSensitiveMLP(n_items=32), DeepSets(), SetTransformer()):
        assert count_parameters(m) < 3_000_000
