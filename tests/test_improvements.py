"""Tests for the improvement-round upgrades (distributional metrics, normalized
degeneracy, refinement jump test, empirical-estimator metadata)."""
import torch
import pytest

from stabench.groups import SO2, SO3
from stabench.datasets import so2_cloud, so3_cloud, prism_morph
from stabench.methods import (
    BoltzmannFrame, PCAFrameSO3, SO3RelaxedFrame, as_canonical_fn,
)
from stabench.eval import evaluate_method
from stabench.metrics import (
    expected_sample_orbit_defect, normalized_entropy, effective_support,
    adversarial_wasserstein_sensitivity, so3_eig_gap_normalized,
    so2_moment_score_normalized,
)
from stabench.metrics.jumps import refinement_jump_test


def test_normalized_entropy_bounds():
    w_uniform = torch.ones(3, 8) / 8
    assert torch.allclose(normalized_entropy(w_uniform, 8), torch.ones(3), atol=1e-5)
    w_peak = torch.zeros(2, 8); w_peak[:, 0] = 1
    assert torch.all(normalized_entropy(w_peak, 8) < 1e-4)


def test_effective_support():
    w = torch.tensor([[0.4, 0.4, 0.1, 0.001, 0.099]])
    # four entries exceed 0.1 * max(=0.4)=0.04: 0.4,0.4,0.1,0.099 (only 0.001 below)
    assert effective_support(w, rel_thresh=0.1)[0].item() == 4


def test_normalized_degeneracy_in_unit_interval():
    x, _ = so3_cloud(8, 256, eig_gap=0.3, orient=1.0)
    s = so3_eig_gap_normalized(x)
    assert torch.all((s >= 0) & (s <= 1))
    x2, _ = so2_cloud(8, 64, moment_scale=1.0)
    s2 = so2_moment_score_normalized(x2)
    assert torch.all((s2 >= 0) & (s2 <= 1))


def test_expected_vs_mean_orbit_defect():
    """Per-sample orbit defect ~ 0 (every pose is on-orbit) while the mean can
    blur off-orbit (the B.1 distinction)."""
    g = SO3()
    x, _ = so3_cloud(4, 128, eig_gap=0.05, orient=1.0)  # near Sigma -> multimodal
    ref, _ = so3_cloud(1, 128, eig_gap=0.4, orient=1.0)
    out = BoltzmannFrame(g, ref[0], eps=0.05, grid_size=64)(x)
    eod = expected_sample_orbit_defect(out.pose_samples, out.pose_weights, x, g)
    assert eod["expected_sample_orbit_defect"].max() < 1e-3   # faithful distribution
    # the mean-blur defect is a separate quantity (>= per-sample)
    assert eod["mean_blur_orbit_defect"].mean() >= eod["expected_sample_orbit_defect"].mean() - 1e-6


def test_adversarial_wasserstein_finite():
    g = SO3()
    x, _ = so3_cloud(3, 128, eig_gap=0.1, orient=1.0)
    ref, _ = so3_cloud(1, 128, eig_gap=0.4, orient=1.0)
    m = BoltzmannFrame(g, ref[0], eps=0.05, grid_size=48)
    from stabench.methods.base import as_prob_fn
    aw = adversarial_wasserstein_sensitivity(as_prob_fn(m), x, g, r=1e-2, restarts=3)
    assert torch.all(torch.isfinite(aw["per_example"]))
    assert aw["mean"] >= 0


def test_eval_reports_empirical_estimator_and_wasserstein():
    g = SO3()
    x, _ = so3_cloud(4, 128, eig_gap=0.3, orient=1.0)
    ref, _ = so3_cloud(1, 128, eig_gap=0.4, orient=1.0)
    r = evaluate_method(BoltzmannFrame(g, ref[0], eps=0.05, grid_size=48), g, x,
                        do_jacobian=False, do_adversarial=False)
    assert r["invariance_defect"]["estimator"] in ("empirical-sampled", "exact-enumeration")
    # distributional metrics present, and Wasserstein sensitivity replaces nan
    assert "distributional_orbit" in r
    assert "wasserstein_sensitivity" in r
    assert r["wasserstein_sensitivity"]["mean"] == r["wasserstein_sensitivity"]["mean"]  # not nan


def test_refinement_distinguishes_jump_from_collapse():
    g = SO3()
    # fixed generator so all resolutions refine the SAME path (deterministic)
    path = lambda n: prism_morph(steps=n, generator=torch.Generator().manual_seed(0))
    hard = refinement_jump_test(path, as_canonical_fn(PCAFrameSO3(), g),
                                resolutions=(100, 200, 400))
    relaxed = refinement_jump_test(path, as_canonical_fn(SO3RelaxedFrame(0.05), g),
                                   resolutions=(100, 200, 400))
    assert hard["verdict"] == "jump"
    assert relaxed["verdict"] != "jump"
