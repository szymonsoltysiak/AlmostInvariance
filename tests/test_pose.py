"""Tests for Phase 4: symmetric-solid stabilizer groups and pose-ambiguity metrics."""
import torch
import pytest

from stabench.groups import SO3
from stabench.groups.rotations import is_rotation
from stabench.datasets.symmetric_solids import (
    octahedral_group, tetrahedral_group, cyclic_z_group, dihedral_z_group,
    symmetric_solid,
)
from stabench.distances import chamfer_distance
from stabench.methods import BoltzmannFrame, FiniteFrame
from stabench.metrics import mode_recall_precision, symmetry_mass


def _closed(G, tol=1e-4):
    prod = torch.einsum("kij,mjl->kmil", G, G).reshape(-1, 3, 3)
    for p in prod:
        d = torch.linalg.matrix_norm(G - p.unsqueeze(0), dim=(-2, -1))
        if d.min() >= tol:
            return False
    return True


@pytest.mark.parametrize("G,order", [
    (octahedral_group(), 24), (tetrahedral_group(), 12),
    (cyclic_z_group(12), 12), (dihedral_z_group(12), 24),
])
def test_stabilizer_group_valid_and_closed(G, order):
    assert G.shape[0] == order
    assert torch.all(is_rotation(G, tol=1e-4))
    assert _closed(G), "group not closed under composition"


def test_tetrahedral_is_subgroup_of_octahedral():
    O, T = octahedral_group(), tetrahedral_group()
    for t in T:
        d = torch.linalg.matrix_norm(O - t.unsqueeze(0), dim=(-2, -1))
        assert d.min() < 1e-4


def test_chamfer_recognizes_symmetry():
    """A stabilizer element maps the solid to itself -> Chamfer ~ 0."""
    x, R_gt, x0, G = symmetric_solid("cube", batch=1)
    for s in G[:5]:
        rotated = (s @ x0.T).T.unsqueeze(0)
        assert chamfer_distance(rotated, x0.unsqueeze(0)).item() < 1e-4


def test_single_pose_misses_equivalent_poses():
    """A single-pose selector recovers ~1/|Stab| of the equivalent poses;
    a Boltzmann frame recovers far more."""
    g = SO3()
    x, R_gt, x0, G = symmetric_solid("tetrahedron", batch=4)
    equiv = torch.einsum("bij,kjl->bkil", R_gt, G)
    single = FiniteFrame(g, x0, k=1, grid_size=800, metric="chamfer")(x)
    boltz = BoltzmannFrame(g, x0, eps=0.02, grid_size=800, metric="chamfer")(x)

    s_s, s_w = single.finite_frame, torch.ones(4, 1) / 1
    rp_single = mode_recall_precision(s_s, s_w, equiv, g, tol=0.4)
    rp_boltz = mode_recall_precision(boltz.pose_samples, boltz.pose_weights,
                                     equiv, g, tol=0.4)
    assert rp_single["recall"].mean() < 0.2          # ~1/12
    assert rp_boltz["recall"].mean() > rp_single["recall"].mean()


def test_symmetry_mass_high_for_true_poses():
    g = SO3()
    x, R_gt, x0, G = symmetric_solid("cube", batch=4)
    equiv = torch.einsum("bij,kjl->bkil", R_gt, G)
    out = FiniteFrame(g, x0, k=1, grid_size=800, metric="chamfer")(x)
    w = torch.ones(4, 1)
    sm = symmetry_mass(out.finite_frame, w, g, equiv, tol=0.4)
    assert sm.mean() > 0.9        # the selected pose lies on the equivalent set
