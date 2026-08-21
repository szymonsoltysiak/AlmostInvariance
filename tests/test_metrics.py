"""Unit + property tests for metrics, degeneracy scores, and frames."""
import torch
import pytest

from stabench.groups import SO2, SO3, Cyclic, Permutation
from stabench.datasets import so2_cloud, so3_cloud, cyclic_shape, permutation_points
from stabench.methods import (
    SO2MomentAlignment, PCAFrameSO3, SO3RelaxedFrame, NoCanon, cutoff,
    as_canonical_fn,
)
from stabench.metrics import (
    invariance_defect, orbit_defect, random_sensitivity, frame_rigidity,
    so2_moment_score, so3_eig_gap_score, sorting_gap_score, pose_entropy,
    weight_perplexity,
)


def test_cutoff_boundaries():
    s = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    c = cutoff(s, t=1.0)
    assert c[0] == 0 and c[2] == 0        # <= t -> 0
    assert c[4] == 1 and c[5] == 1        # >= 2t -> 1
    assert 0 < c[3] < 1                    # transition


def test_analytic_invariance_regular_locus():
    """Hard moment alignment is (nearly) invariant away from the singular set."""
    g = SO2()
    x, _ = so2_cloud(16, 32, moment_scale=1.0)
    fn = as_canonical_fn(SO2MomentAlignment(), g)
    inv = invariance_defect(fn, x, g)
    assert inv["mean"] < 1e-4


def test_pca_invariance_and_on_orbit():
    g = SO3()
    x, _ = so3_cloud(8, 128, eig_gap=0.4, orient=1.0)
    fn = as_canonical_fn(PCAFrameSO3(), g)
    assert invariance_defect(fn, x, g)["mean"] < 1e-3
    assert orbit_defect(fn, x, g)["mean"] < 1e-3   # PCA frame stays on orbit


def test_nocanon_is_stable_but_not_invariant():
    g = SO2()
    x, _ = so2_cloud(8, 32, moment_scale=1.0)
    fn = as_canonical_fn(NoCanon(), g)
    # identity map: not invariant (moves with the group)
    assert invariance_defect(fn, x, g)["mean"] > 0.1
    # but perfectly on-orbit and low sensitivity ~1
    assert orbit_defect(fn, x, g)["mean"] < 1e-5
    assert abs(random_sensitivity(fn, x, r=1e-2)["mean"] - 1.0) < 0.1


def test_relaxed_frame_collapses_rigidity():
    g = SO3()
    x, _ = so3_cloud(6, 128, eig_gap=0.3, orient=1.0)
    out = SO3RelaxedFrame()(x)
    rig = frame_rigidity(out.frame)
    # relaxed frame is non-orthogonal -> positive orthogonality defect
    assert rig["orthogonality_defect"].mean() > 0.1


def test_frame_rigidity_identity():
    I = torch.eye(3).expand(4, 3, 3)
    rig = frame_rigidity(I)
    assert torch.allclose(rig["orthogonality_defect"], torch.zeros(4), atol=1e-5)
    assert torch.allclose(rig["det"], torch.ones(4), atol=1e-5)
    assert torch.allclose(rig["condition_number"], torch.ones(4), atol=1e-4)


# --- degeneracy scores: zero exactly on the singular set -------------------
def test_so2_moment_score_zero_on_symmetric():
    # a perfectly symmetric ring has vanishing weight-1 moment
    k = torch.arange(6).float()
    ring = torch.stack([torch.cos(2 * torch.pi * k / 6), torch.sin(2 * torch.pi * k / 6)], -1)
    x = ring.unsqueeze(0)
    assert so2_moment_score(x).item() < 1e-5
    # asymmetric cloud has positive score
    x2, _ = so2_cloud(4, 32, moment_scale=1.0)
    assert so2_moment_score(x2).min() > 1e-3


def test_so3_eig_gap_zero_on_repeated_eigenvalue():
    # isotropic-in-two-axes cloud -> repeated eigenvalue -> gap ~ 0
    pts = torch.randn(1, 500, 3)
    pts[..., 1] = pts[..., 0]  # force two equal-variance directions won't hold; scale instead
    pts = torch.randn(1, 2000, 3) * torch.tensor([1.0, 1.0, 3.0])
    assert so3_eig_gap_score(pts).item() < 0.2


def test_sorting_gap_zero_on_tie():
    scores = torch.tensor([[1.0, 1.0, 2.0, 3.0]])
    assert sorting_gap_score(scores).item() < 1e-6
    scores2 = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    assert sorting_gap_score(scores2).item() == pytest.approx(1.0)


# --- probability frame normalization ---------------------------------------
def test_pose_entropy_bounds():
    # uniform weights -> max entropy log K
    w = torch.ones(3, 8) / 8
    assert torch.allclose(pose_entropy(w), torch.full((3,), torch.log(torch.tensor(8.0))), atol=1e-5)
    assert torch.allclose(weight_perplexity(w), torch.full((3,), 8.0), atol=1e-4)
    # concentrated weight -> ~0 entropy
    w2 = torch.zeros(2, 8); w2[:, 0] = 1
    assert torch.all(pose_entropy(w2) < 1e-4)
