"""Shared plumbing for experiment runners."""
from __future__ import annotations

import torch

from .. import report
from ..eval import evaluate_method, per_example_table, strip_tensors
from ..methods import (
    BoltzmannFrame, CyclicMomentAlignment, FiniteFrame, HardSorting, NoCanon,
    PCAFrameSO3, SO2MomentAlignment, SO2SoftCollapse, SO3RelaxedFrame, SoftSort,
)
from ..groups import SO2, SO3, Cyclic, Permutation, build_group
from ..datasets import cyclic_shape, permutation_points, so2_cloud, so3_cloud
from ..metrics import (
    so2_moment_score, so2_moment_score_normalized, so3_eig_gap_normalized,
    so3_eig_gap_score, so3_orientation_moment_score, sorting_gap_normalized,
    sorting_gap_score,
)


def build_swept_dataset(group_name, n_per_level, levels, device, generator):
    """Build a test set spanning a range of degeneracy levels; return
    ``(x, degeneracy_fn, degeneracy_fn_normalized, reference_clean, group)``."""
    g = build_group(group_name)
    xs = []
    if isinstance(g, Cyclic):
        for a in levels:
            xs.append(cyclic_shape(n_per_level, n=g.n, asym=a, noise=0.01,
                                   device=device, generator=generator)[0])
        deg, degn = so2_moment_score, so2_moment_score_normalized
        ref = cyclic_shape(1, n=g.n, asym=max(levels), device=device, generator=generator)[0][0]
    elif isinstance(g, SO2):
        for a in levels:
            xs.append(so2_cloud(n_per_level, 48, moment_scale=a, noise=0.01,
                                device=device, generator=generator)[0])
        deg, degn = so2_moment_score, so2_moment_score_normalized
        ref = so2_cloud(1, 48, moment_scale=max(levels), device=device, generator=generator)[0][0]
    elif isinstance(g, SO3):
        for a in levels:
            xs.append(so3_cloud(n_per_level, 256, eig_gap=a, orient=1.0, noise=0.01,
                                device=device, generator=generator)[0])
        deg, degn = so3_eig_gap_score, so3_eig_gap_normalized
        ref = so3_cloud(1, 256, eig_gap=max(levels), orient=1.0, device=device, generator=generator)[0][0]
    elif isinstance(g, Permutation):
        for a in levels:
            xs.append(permutation_points(n_per_level, n=g.n, gap=a, noise=0.01,
                                         device=device, generator=generator)[0])
        deg = lambda x: sorting_gap_score(x[..., 0])
        degn = lambda x: sorting_gap_normalized(x[..., 0])
        ref = permutation_points(1, n=g.n, gap=max(levels), device=device, generator=generator)[0][0]
    else:
        raise ValueError(group_name)
    return torch.cat(xs, dim=0), deg, degn, ref, g


def build_roster(group, reference, quick=False):
    """Method roster appropriate to the group (analytic hard, soft/relaxed,
    probabilistic, finite, no-canon)."""
    gs = min(48 if quick else 96, 720)
    if isinstance(group, Cyclic):
        return [NoCanon(), CyclicMomentAlignment(group.n),
                BoltzmannFrame(group, reference, eps=0.05),
                FiniteFrame(group, reference, k=group.n)]
    if isinstance(group, SO2):
        return [NoCanon(), SO2MomentAlignment(), SO2SoftCollapse(t=0.1),
                BoltzmannFrame(group, reference, eps=0.05, grid_size=gs),
                FiniteFrame(group, reference, k=3, grid_size=gs)]
    if isinstance(group, SO3):
        return [NoCanon(), PCAFrameSO3(), SO3RelaxedFrame(epsilon=0.05),
                BoltzmannFrame(group, reference, eps=0.05, grid_size=gs),
                FiniteFrame(group, reference, k=3, grid_size=gs)]
    if isinstance(group, Permutation):
        return [NoCanon(), HardSorting(group), SoftSort(tau=0.1), SoftSort(tau=0.01),
                BoltzmannFrame(group, reference, eps=0.05, grid_size=gs)]
    raise ValueError(group.name)


PARETO_COLUMNS = [
    ("Inv defect", "invariance_defect.mean"),
    ("Orbit defect", "orbit_defect.mean"),
    ("Rand sens (mean)", "random_sensitivity.mean"),
    ("Adv sens (p95)", "adversarial_sensitivity.p95"),
    ("Identity ratio", "identity_preservation.preservation_ratio"),
    ("Cost (s)", "cost_sec_per_batch"),
]
