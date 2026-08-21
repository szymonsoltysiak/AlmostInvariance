"""Property tests for the orbit solver: on-orbit distance is zero, off-orbit is
positive, and orbit distance is group-invariant."""
import torch
import pytest

from stabench.groups import SO2, SO3, Cyclic, Permutation
from stabench.datasets import so2_cloud, so3_cloud, cyclic_shape, permutation_points
from stabench.orbit import OrbitSolver, calibrate

CASES = [
    (SO2(), lambda: so2_cloud(16, 32, 1.0)[0]),
    (SO3(), lambda: so3_cloud(8, 128, 0.4, 1.0)[0]),
    (Cyclic(4), lambda: cyclic_shape(16, n=4, asym=0.4)[0]),
    (Permutation(6), lambda: permutation_points(16, n=6, gap=0.4)[0]),
]


@pytest.mark.parametrize("g,gen", CASES, ids=[c[0].name for c in CASES])
def test_on_orbit_zero(g, gen):
    x = gen()
    y, _ = g.random_transform(x)
    d = OrbitSolver(g).solve(y, x).distance
    assert d.max() < 1e-3, f"{g.name}: on-orbit distance {d.max()}"


@pytest.mark.parametrize("g,gen", CASES, ids=[c[0].name for c in CASES])
def test_off_orbit_positive(g, gen):
    x = gen()
    y, _ = g.random_transform(x)
    y = y + 0.3 * torch.randn_like(y)
    d = OrbitSolver(g).solve(y, x).distance
    assert d.min() > 1e-2, f"{g.name}: off-orbit distance too small {d.min()}"


@pytest.mark.parametrize("g,gen", CASES, ids=[c[0].name for c in CASES])
def test_orbit_distance_invariant(g, gen):
    """d(h.y, G.x) == d(y, G.x) for any h in G (orbit is G-invariant)."""
    x = gen()
    y, _ = g.random_transform(x)
    y = y + 0.1 * torch.randn_like(y)
    h = g.sample(x.shape[0])
    d0 = OrbitSolver(g).solve(y, x).distance
    d1 = OrbitSolver(g).solve(g.act(h, y), x).distance
    assert torch.allclose(d0, d1, atol=1e-2), f"{g.name}: orbit distance not invariant"


@pytest.mark.parametrize("g,gen", CASES, ids=[c[0].name for c in CASES])
def test_calibration_passes(g, gen):
    rep = calibrate(g, gen(), noise_scale=0.2)
    assert rep["passed"], rep
