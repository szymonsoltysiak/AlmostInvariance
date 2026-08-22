"""Tests for the ICLR real-data loaders (Waymo v2, SPICE, LiDAR object cache).

These check the properties the science depends on -- unit conversion, split
leakage, covariance-preserving resampling, unprojection geometry -- rather than
merely that the code runs.
"""
import json
import math
import os

import numpy as np
import pytest
import torch

from stabench.datasets.lidar_objects import (ObjectObservation,
                                             SequentialLidarObjects,
                                             batch_observations, resample_cloud)
from stabench.datasets.waymo import (points_in_box, range_image_to_points)

SPICE_FIXTURE = os.path.join(
    os.environ.get("STABENCH_DATA", "data"), "spice", "SPICE-test.hdf5")
needs_spice = pytest.mark.skipif(not os.path.exists(SPICE_FIXTURE),
                                 reason="SPICE fixture not downloaded")


# --------------------------------------------------------------- resampling
def test_resample_preserves_covariance_where_padding_would_not():
    """Every degeneracy score is a covariance ratio, so the fixed-size batching
    step must not distort the covariance.  Zero-padding does; resampling does
    not.  This is the reason the loader resamples."""
    rng = np.random.default_rng(0)
    p = rng.normal(size=(40, 3)) * np.array([6.0, 1.0, 0.4])
    r = resample_cloud(p, 512)
    c0, c1 = np.cov(p.T), np.cov(r.T)
    assert np.allclose(np.diag(c1) / np.diag(c0), 1.0, atol=0.35)
    padded = np.vstack([p, np.zeros((472, 3))])
    assert (np.diag(np.cov(padded.T)) / np.diag(c0)).max() < 0.3   # badly wrong


def test_resample_preserves_syaw_specifically():
    from stabench.metrics.degeneracy import yaw_eigengap_normalized
    rng = np.random.default_rng(1)
    p = (rng.normal(size=(37, 3)) * np.array([5.0, 1.0, 0.5])).astype(np.float32)
    a = yaw_eigengap_normalized(torch.from_numpy(p).unsqueeze(0))
    b = yaw_eigengap_normalized(torch.from_numpy(resample_cloud(p, 256)).unsqueeze(0))
    assert abs(float(a) - float(b)) < 0.1


def test_resample_downsamples_without_replacement_and_upsamples_with():
    rng = np.random.default_rng(2)
    big = rng.normal(size=(1000, 3))
    down = resample_cloud(big, 100)
    assert down.shape == (100, 3)
    assert len({tuple(r) for r in down}) == 100          # no duplicates
    small = rng.normal(size=(7, 3))
    up = resample_cloud(small, 50)
    assert up.shape == (50, 3)
    assert len({tuple(r) for r in up}) == 7              # only the real points


def test_resample_is_deterministic_given_a_seed():
    p = np.random.default_rng(3).normal(size=(60, 3))
    assert np.array_equal(resample_cloud(p, 32, seed=7), resample_cloud(p, 32, seed=7))


def test_resample_handles_an_empty_crop():
    assert resample_cloud(np.zeros((0, 3)), 16).shape == (16, 3)


def test_batch_observations_shape_and_dtype():
    rng = np.random.default_rng(4)
    b = batch_observations([rng.normal(size=(n, 3)) for n in (5, 300, 61)], 64)
    assert b.shape == (3, 64, 3) and b.dtype == torch.float32


# ------------------------------------------------------------- object cache
def test_object_cache_roundtrip_and_track_grouping(tmp_path):
    store = SequentialLidarObjects(str(tmp_path), "test", "0", "val")
    rng = np.random.default_rng(5)
    obs = []
    # two tracks, deliberately written OUT of chronological order
    for tid, stamps in (("A", [30, 10, 20]), ("B", [15, 5])):
        for t in stamps:
            obs.append(ObjectObservation(
                example_id=f"log|{t}|{tid}", track_id=tid, log_id="log",
                time_index=t, timestamp=t,
                points=rng.normal(size=(rng.integers(5, 40), 3)).astype(np.float32),
                n_points=0, range_m=20.0, box_dims=(4.0, 2.0, 1.6),
                yaw_gt=0.1, category="VEHICLE", num_lidar_points_in_box=10))
    for o in obs:
        o.n_points = o.points.shape[0]
    assert store.write_log("log", obs) == 5

    idx = store.build_index(force=True)
    assert idx["n_observations"] == 5 and idx["n_logs"] == 1
    # track_length must be filled in at write time
    lens = {r["track_id"]: r["track_length"] for r in idx["observations"]}
    assert lens == {"A": 3, "B": 2}

    pts, meta = store.load_log("log")
    assert len(pts) == 5
    for p, m in zip(pts, meta):
        assert p.shape[0] == m["n_points"]

    tracks = dict((tid, (p, m)) for tid, p, m in store.tracks("log"))
    assert set(tracks) == {"A", "B"}
    # chronological order is required: A3 would fabricate pose jumps otherwise
    for tid, (_, m) in tracks.items():
        stamps = [x["timestamp"] for x in m]
        assert stamps == sorted(stamps)


def test_object_cache_min_track_length_filter(tmp_path):
    store = SequentialLidarObjects(str(tmp_path), "t", "0", "val")
    obs = [ObjectObservation(f"e{i}", "A" if i < 4 else "B", "log", i, i,
                             np.zeros((3, 3), np.float32), 3, 1.0, (1, 1, 1),
                             0.0, "VEHICLE", 3) for i in range(6)]
    store.write_log("log", obs)
    assert [t for t, _, _ in store.tracks("log", min_length=3)] == ["A"]


def test_object_cache_empty_log_is_a_noop(tmp_path):
    store = SequentialLidarObjects(str(tmp_path), "t", "0", "val")
    assert store.write_log("log", []) == 0
    assert store.logs() == []


# --------------------------------------------------------- waymo geometry
def _synthetic_range_image(H=64, W=2650, row=20, col=700, r=17.3, nlz=False):
    ri = np.zeros((H, W, 4), dtype=np.float32)
    ri[row, col, 0] = r
    ri[row, col, 1] = 1.0
    if nlz:
        ri[row, col, 3] = 1.0
    return ri


def test_unprojection_matches_the_analytic_convention():
    """Guards the inclination reversal, azimuth direction and extrinsic
    application all at once -- the three things easy to get subtly wrong."""
    H, W = 64, 2650
    incl = np.linspace(-0.3, 0.05, H)
    ext = np.eye(4)
    ext[2, 3] = 2.0
    row, col, r = 20, 700, 17.3
    pts, inten, mask = range_image_to_points(
        _synthetic_range_image(H, W, row, col, r), ext, incl)
    i_exp = incl[::-1][row]
    az = ((W - 0.5 - col) / W * 2 - 1) * np.pi - math.atan2(ext[1, 0], ext[0, 0])
    exp = np.array([r * np.cos(i_exp) * np.cos(az),
                    r * np.cos(i_exp) * np.sin(az),
                    r * np.sin(i_exp)]) + ext[:3, 3]
    assert pts.shape == (1, 3)
    assert np.abs(pts[0] - exp).max() < 1e-5
    assert inten[0] == pytest.approx(1.0)
    assert mask.sum() == 1


def test_unprojection_preserves_range_from_the_sensor_origin():
    incl = np.linspace(-0.3, 0.05, 64)
    ext = np.eye(4)
    ext[:3, 3] = [1.5, -0.4, 2.1]
    r = 31.7
    pts, _, _ = range_image_to_points(_synthetic_range_image(r=r), ext, incl)
    assert np.linalg.norm(pts[0] - ext[:3, 3]) == pytest.approx(r, rel=1e-5)


def test_unprojection_drops_invalid_and_no_label_zone_returns():
    incl = np.linspace(-0.3, 0.05, 64)
    ext = np.eye(4)
    assert range_image_to_points(_synthetic_range_image(nlz=True), ext, incl)[0].shape[0] == 0
    assert range_image_to_points(_synthetic_range_image(nlz=True), ext, incl,
                                 keep_nlz=True)[0].shape[0] == 1
    assert range_image_to_points(np.zeros((64, 2650, 4), np.float32),
                                 ext, incl)[0].shape[0] == 0


def test_unprojection_ego_motion_compensation_is_identity_for_identity_poses():
    """With an identity pixel pose and identity frame pose, compensation must
    not move the points -- otherwise the correction has a sign error that would
    silently distort every crop."""
    H, W = 8, 32
    incl = np.linspace(-0.2, 0.2, H)
    ext = np.eye(4)
    ri = np.zeros((H, W, 4), dtype=np.float32)
    ri[:, :, 0] = 10.0
    plain, _, _ = range_image_to_points(ri, ext, incl)
    pose = np.zeros((H, W, 6))
    pose[..., 2] = 1e-12          # nonzero so the pixel counts as posed
    comp, _, _ = range_image_to_points(ri, ext, incl, pixel_pose=pose,
                                       frame_pose=np.eye(4))
    assert comp.shape == plain.shape
    assert np.abs(comp - plain).max() < 1e-4


def test_unprojection_ego_compensation_applies_a_known_translation():
    H, W = 4, 16
    incl = np.linspace(-0.1, 0.1, H)
    ri = np.zeros((H, W, 4), dtype=np.float32)
    ri[:, :, 0] = 5.0
    plain, _, _ = range_image_to_points(ri, np.eye(4), incl)
    pose = np.zeros((H, W, 6))
    pose[..., 3] = 7.0            # +7 m in world x
    pose[..., 2] = 1e-12
    comp, _, _ = range_image_to_points(ri, np.eye(4), incl, pixel_pose=pose,
                                       frame_pose=np.eye(4))
    assert np.allclose(comp - plain, np.array([7.0, 0.0, 0.0]), atol=1e-4)


def test_points_in_box_respects_orientation():
    cloud = np.array([[0.0, 1.5, 0.0]], dtype=np.float32)
    box = ([0.0, 0.0, 0.0], [4.0, 2.0, 1.8])
    # heading 0: 1.5 exceeds the 1.0 half-width -> outside
    assert not bool(points_in_box(cloud, *box, 0.0)[0][0])
    # heading 90 deg: the long axis now points along y -> inside
    m, local = points_in_box(cloud, *box, math.pi / 2)
    assert bool(m[0])
    assert np.allclose(local[0], [1.5, 0.0, 0.0], atol=1e-5)


def test_points_in_box_coarse_prefilter_never_drops_interior_points():
    """The prefilter is an optimisation; it must be exact.  Compare against a
    brute-force oriented-box test over random clouds and headings."""
    rng = np.random.default_rng(6)
    for _ in range(20):
        cloud = (rng.normal(size=(2000, 3)) * 3).astype(np.float32)
        center = rng.normal(size=3).astype(np.float32)
        size = np.array([4.5, 2.0, 1.7], dtype=np.float32)
        heading = float(rng.uniform(-math.pi, math.pi))
        mask, _ = points_in_box(cloud, center, size, heading)
        c, s = math.cos(-heading), math.sin(-heading)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
        ref = np.all(np.abs((cloud - center) @ Rz.T) <= size / 2, axis=-1)
        assert np.array_equal(mask, ref)


def test_points_in_box_handles_no_survivors():
    m, local = points_in_box(np.array([[100.0, 100.0, 100.0]], np.float32),
                             [0, 0, 0], [1, 1, 1], 0.0)
    assert not m.any() and local.shape == (1, 3)


# ------------------------------------------------------------------- SPICE
@needs_spice
def test_spice_units_give_physical_bond_lengths():
    """Validates the bohr->Angstrom conversion against chemistry: if the
    conversion were missing, nearest-neighbour distances would be ~1.9x too
    large and every degeneracy score would still 'look' fine."""
    from stabench.datasets import spice
    idx = spice.build_index(SPICE_FIXTURE,
                            cache_path="/tmp/_spice_test_idx.json", verbose=False)
    recs = spice.load_molecules([idx["molecules"][0]["key"]], path=SPICE_FIXTURE)
    R = recs[0]["R"][0]
    d = torch.cdist(R, R)
    d.fill_diagonal_(float("inf"))
    nn = d.min(dim=1).values
    assert 0.85 < float(nn.min()) < 1.8            # covalent bond range
    assert float(nn.median()) < 2.0


@needs_spice
def test_spice_forces_are_negative_gradient_with_sane_magnitude():
    from stabench.datasets import spice
    import h5py
    idx = spice.build_index(SPICE_FIXTURE, cache_path="/tmp/_spice_test_idx.json",
                            verbose=False)
    key = idx["molecules"][0]["key"]
    rec = spice.load_molecules([key], path=SPICE_FIXTURE)[0]
    with h5py.File(SPICE_FIXTURE, "r") as h:
        grad = np.asarray(h[key]["dft_total_gradient"][:])[0]
    expect = -grad * spice.GRAD_TO_FORCE
    assert np.allclose(rec["F"][0].numpy(), expect, rtol=1e-4)
    assert 1.0 < float(rec["F"].norm(dim=-1).mean()) < 1000.0


@needs_spice
def test_spice_molecule_split_is_disjoint_and_deterministic():
    """Conformers of one molecule must never straddle splits: they are far more
    similar to each other than two random molecules, so a conformer-level split
    would make the test set nearly a copy of training."""
    from stabench.datasets import spice
    idx = spice.build_index(SPICE_FIXTURE, cache_path="/tmp/_spice_test_idx.json",
                            verbose=False)
    a = spice.molecule_split(idx, seed=0)
    b = spice.molecule_split(idx, seed=0)
    assert a == b
    keys = [set(a[k]) for k in ("train", "val", "test")]
    assert not (keys[0] & keys[1]) and not (keys[0] & keys[2]) and not (keys[1] & keys[2])
    assert sum(len(k) for k in keys) == idx["n_molecules"]
    assert spice.molecule_split(idx, seed=1) != a       # seed actually matters


@needs_spice
def test_spice_uniform_batches_have_one_atom_count_each():
    """Padding would corrupt the covariance, so batches must be atom-count
    uniform instead."""
    from stabench.datasets import spice
    idx = spice.build_index(SPICE_FIXTURE, cache_path="/tmp/_spice_test_idx.json",
                            verbose=False)
    recs = spice.load_molecules([m["key"] for m in idx["molecules"][:12]],
                               path=SPICE_FIXTURE)
    seen = 0
    for R, E, F, Z, meta in spice.uniform_batches(recs, batch_size=5):
        assert R.shape[1] == Z.shape[0] == meta["n_atoms"]
        assert R.shape[0] == E.shape[0] == F.shape[0] == len(meta["example_id"])
        assert F.shape == R.shape
        seen += R.shape[0]
    assert seen == sum(r["R"].shape[0] for r in recs)


@needs_spice
def test_spice_energy_centering_removes_the_per_molecule_offset():
    from stabench.datasets import spice
    idx = spice.build_index(SPICE_FIXTURE, cache_path="/tmp/_spice_test_idx.json",
                            verbose=False)
    key = [m["key"] for m in idx["molecules"] if m["n_conformers"] > 3][0]
    c = spice.load_molecules([key], path=SPICE_FIXTURE, center=True)[0]
    u = spice.load_molecules([key], path=SPICE_FIXTURE, center=False)[0]
    assert abs(float(c["E"].mean())) < 1e-2
    assert abs(float(u["E"].mean())) > 1.0
    # centering must not touch the forces (a constant has zero gradient)
    assert torch.allclose(c["F"], u["F"])


@needs_spice
def test_spice_index_counts_malformed_groups_instead_of_hiding_them():
    from stabench.datasets import spice
    idx = spice.build_index(SPICE_FIXTURE, cache_path="/tmp/_spice_test_idx.json",
                            verbose=False)
    assert "n_skipped" in idx and "n_groups_in_file" in idx
    assert idx["n_molecules"] + idx["n_skipped"] == idx["n_groups_in_file"]


def test_atomic_masses_are_correct_for_common_elements():
    from stabench.datasets.spice import atomic_masses
    m = atomic_masses(torch.tensor([1, 6, 7, 8, 16]))
    assert m[0] == pytest.approx(1.008, abs=1e-3)
    assert m[1] == pytest.approx(12.011, abs=1e-3)
    assert m[3] == pytest.approx(15.999, abs=1e-3)
    assert atomic_masses(torch.tensor([9999]))[0] > 0     # clamped, not crashed


# ------------------------------------------------------- sensor occlusion (A5)
def test_sensor_occlusion_moves_the_degeneracy_score_where_iid_dropout_does_not():
    """The plan (§9) requires simulated sensor occlusion rather than IID dropout,
    and the reason is measurable: a contiguous angular wedge changes the object's
    apparent shape (and so its covariance and degeneracy score), while thinning
    points uniformly leaves the covariance almost untouched."""
    from stabench.metrics.degeneracy import yaw_eigengap_normalized
    from stabench.perturbations import point_dropout, sensor_occlusion
    torch.manual_seed(0)
    x = (torch.randn(1, 3000, 3) * torch.tensor([2.5, 0.9, 0.7])
         + torch.tensor([20.0, 3.0, 0.0]))
    base = float(yaw_eigengap_normalized(x))
    occ, mask = sensor_occlusion(x, 0.4, return_mask=True)
    keep_frac = float(mask.float().mean())
    assert 0.0 < keep_frac < 1.0                      # actually removed points
    drop = point_dropout(x, 1 - keep_frac,
                         generator=torch.Generator().manual_seed(1))
    d_occ = abs(float(yaw_eigengap_normalized(occ)) - base)
    d_iid = abs(float(yaw_eigengap_normalized(drop)) - base)
    assert d_occ > 3 * d_iid


def test_sensor_occlusion_is_monotone_in_alpha_and_never_empties_the_cloud():
    from stabench.perturbations import sensor_occlusion
    torch.manual_seed(1)
    x = (torch.randn(2, 2000, 3) * torch.tensor([2.0, 1.0, 0.8])
         + torch.tensor([15.0, -4.0, 0.0]))
    kept = []
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        out, mask = sensor_occlusion(x, a, return_mask=True)
        kept.append(int(mask.sum()))
        assert out.shape == x.shape                    # shape is preserved
        assert torch.isfinite(out).all()
        assert int(mask.sum(dim=1).min()) >= 4         # never fully emptied
    assert kept == sorted(kept, reverse=True)          # monotone in alpha


def test_sensor_occlusion_alpha_zero_is_the_identity():
    from stabench.perturbations import sensor_occlusion
    x = torch.randn(2, 500, 3) + torch.tensor([10.0, 0.0, 0.0])
    assert torch.allclose(sensor_occlusion(x, 0.0), x)


def test_sensor_occlusion_removes_a_contiguous_wedge_not_a_random_subset():
    """The removed set must be contiguous in azimuth -- that is what makes it a
    model of an occluder rather than of noise."""
    from stabench.perturbations import sensor_occlusion
    torch.manual_seed(2)
    x = torch.randn(1, 1500, 3) * 2.0 + torch.tensor([12.0, 0.0, 0.0])
    _, mask = sensor_occlusion(x, 0.5, return_mask=True)
    rel = x[0]
    az = torch.atan2(rel[:, 1], rel[:, 0])
    centre = torch.atan2(rel[:, 1].mean(), rel[:, 0].mean())
    delta = torch.remainder(az - centre + math.pi, 2 * math.pi) - math.pi
    removed, keptd = delta[~mask[0]].abs(), delta[mask[0]].abs()
    # every removed point is angularly closer to the wedge centre than every
    # kept point: the removed set is exactly an interval in azimuth
    assert float(removed.max()) <= float(keptd.min()) + 1e-6


def test_sensor_occlusion_is_registered_in_the_perturbation_table():
    from stabench.perturbations import PERTURBATIONS
    assert "sensor_occlusion" in PERTURBATIONS
