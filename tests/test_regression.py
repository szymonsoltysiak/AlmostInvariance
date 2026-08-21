"""Regression tests locking in the *corrected* conclusions of the toy cases.

These encode the qualitative findings of Phases 0/2 so a future change that
breaks them is caught (the plan's "regression tests must preserve ... the
corrected toy cases").
"""
import torch

from stabench.groups import SO3, Cyclic
from stabench.datasets import so3_cloud, cyclic_shape, eigenvalue_loop, prism_morph
from stabench.methods import PCAFrameSO3, SO3RelaxedFrame, CyclicMomentAlignment
from stabench.methods.base import as_canonical_fn
from stabench.metrics import invariance_defect, orbit_defect, frame_rigidity
from stabench.experiments.phase2_loops import _principal_eigenline_holonomy


def test_regression_pca_invariant_and_on_orbit():
    """SO(3) hard PCA: invariant + on-orbit on the regular locus (Exp 3 corrected)."""
    g = SO3()
    x, _ = so3_cloud(16, 256, eig_gap=0.4, orient=1.0)
    fn = as_canonical_fn(PCAFrameSO3(), g)
    assert invariance_defect(fn, x, g)["mean"] < 1e-3
    assert orbit_defect(fn, x, g)["mean"] < 1e-3


def test_regression_relaxed_collapses_at_symmetry():
    """Relaxed frame collapses (det -> 0, non-orthogonal) at the square state
    while the hard PCA frame stays rigid (Exp 3.2 corrected)."""
    seq, widths = prism_morph(steps=120)
    hard = PCAFrameSO3()(seq).frame
    relaxed = SO3RelaxedFrame(0.05)(seq).frame
    hard_rig = frame_rigidity(hard)
    relaxed_rig = frame_rigidity(relaxed)
    # hard stays rigid (|det| ~ 1, orthogonal)
    assert hard_rig["abs_det"].min() > 0.9
    assert hard_rig["orthogonality_defect"].max() < 1e-3
    # relaxed collapses somewhere along the morph
    assert relaxed_rig["abs_det"].min() < 0.1
    assert relaxed_rig["orthogonality_defect"].max() > 0.5


def test_regression_eigenline_holonomy_sign_flip():
    """Example 9.18: oriented eigenvector flips sign after one loop."""
    A, _ = eigenvalue_loop(steps=200, rho=1.0)
    _, endpoint_dot, _ = _principal_eigenline_holonomy(A)
    assert endpoint_dot < -0.5   # sign reversal


def test_regression_cn_hard_tears_but_invariant():
    """C_n hard aligner is C_n-invariant and on-orbit on the regular locus."""
    g = Cyclic(3)
    x, _ = cyclic_shape(32, n=3, asym=0.4, noise=0.0)
    fn = as_canonical_fn(CyclicMomentAlignment(3), g)
    assert invariance_defect(fn, x, g)["mean"] < 1e-4
    assert orbit_defect(fn, x, g)["mean"] < 1e-4
