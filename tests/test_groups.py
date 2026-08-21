"""Unit + property tests for group operations and rotation conversions."""
import torch
import pytest

from stabench.groups import SO2, SO3, Cyclic, Permutation, build_group
from stabench.groups.rotations import (
    ortho6d_to_matrix, quat_to_matrix, axis_angle_to_matrix,
    project_to_so3, geodesic_angle, is_rotation, rot2d,
)

GROUPS = [SO2(), SO3(), Cyclic(3), Cyclic(6), Permutation(5)]


def _cloud(group, B=4, N=8):
    D = 3 if group.name == "SO3" else 2
    if isinstance(group, Permutation):
        N = group.n
        D = 3
    return torch.randn(B, N, D)


@pytest.mark.parametrize("g", GROUPS, ids=[x.name for x in GROUPS])
def test_group_laws(g):
    B = 6
    a = g.sample(B); b = g.sample(B); c = g.sample(B)
    e = g.identity(B)
    x = _cloud(g, B)
    # associativity of the action: (ab).x == a.(b.x)
    lhs = g.act(g.compose(a, b), x)
    rhs = g.act(a, g.act(b, x))
    assert torch.allclose(lhs, rhs, atol=1e-4), "action not associative"
    # identity
    assert torch.allclose(g.act(e, x), x, atol=1e-5)
    # inverse: g^{-1} g . x == x
    assert torch.allclose(g.act(g.compose(g.inverse(a), a), x), x, atol=1e-4)


@pytest.mark.parametrize("g", GROUPS, ids=[x.name for x in GROUPS])
def test_distance_metric_axioms(g):
    B = 6
    a = g.sample(B); b = g.sample(B)
    d_ab = g.distance(a, b)
    d_ba = g.distance(b, a)
    assert torch.allclose(d_ab, d_ba, atol=1e-5), "distance not symmetric"
    assert torch.all(g.distance(a, a) < 5e-3), "d(a,a) != 0"  # float32 arccos
    assert torch.all(d_ab >= -1e-6), "negative distance"


@pytest.mark.parametrize("g", GROUPS, ids=[x.name for x in GROUPS])
def test_isometry(g):
    """Action is by isometries: d_cloud(g.x, g.y) == d_cloud(x, y)."""
    from stabench.distances import pointcloud_rmsd
    B = 5
    x = _cloud(g, B); y = _cloud(g, B)
    a = g.sample(B)
    before = pointcloud_rmsd(x, y)
    after = pointcloud_rmsd(g.act(a, x), g.act(a, y))
    assert torch.allclose(before, after, atol=1e-4)


@pytest.mark.parametrize("g", GROUPS, ids=[x.name for x in GROUPS])
def test_validate(g):
    a = g.sample(8)
    assert torch.all(g.validate(a)), "sampled elements must validate"


def test_cyclic_grid_and_validate():
    g = Cyclic(4)
    grid = g.grid()
    assert grid.shape[0] == 4
    assert torch.all(g.validate(grid))
    # a non-multiple angle is invalid
    assert not g.validate(torch.tensor([0.1]))[0]


def test_permutation_grid_factorial():
    g = Permutation(4)
    assert g.grid().shape == (24, 4)


# --- rotation conversions --------------------------------------------------
def test_ortho6d_is_rotation():
    R = ortho6d_to_matrix(torch.randn(10, 6))
    assert torch.all(is_rotation(R))


def test_quat_roundtrip_and_valid():
    R = quat_to_matrix(torch.randn(10, 4))
    assert torch.all(is_rotation(R))


def test_axis_angle_known():
    # 90 deg about z
    R = axis_angle_to_matrix(torch.tensor([[0., 0., 1.]]), torch.tensor([torch.pi / 2]))
    expected = torch.tensor([[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]])
    assert torch.allclose(R, expected, atol=1e-5)


def test_project_to_so3():
    M = torch.randn(8, 3, 3) * 2
    R = project_to_so3(M)
    assert torch.all(is_rotation(R, tol=1e-4))


def test_geodesic_zero_and_symmetry():
    R = SO3().sample(6)
    assert torch.all(geodesic_angle(R, R) < 5e-3)  # float32 arccos near 1
    S = SO3().sample(6)
    assert torch.allclose(geodesic_angle(R, S), geodesic_angle(S, R), atol=1e-5)


def test_rot2d_known():
    R = rot2d(torch.tensor([torch.pi / 2]))
    assert torch.allclose(R[0], torch.tensor([[0., -1.], [1., 0.]]), atol=1e-6)


def test_build_group():
    assert build_group("SO3").name == "SO3"
    assert build_group("C5").n == 5
    assert build_group("S7").n == 7
    with pytest.raises(ValueError):
        build_group("nonsense")
