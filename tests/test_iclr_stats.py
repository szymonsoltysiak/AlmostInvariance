"""Tests for the statistics added for the ICLR real-data experiments.

The properties checked here are the ones the plan's statistical protocol
actually depends on -- not just "the function returns a number".
"""
import numpy as np
import pytest

from stabench.stats import (conditioned_bins, grouped_bootstrap_ci, loglog_fit,
                            paired_bootstrap_ci, partial_spearman, spearman,
                            spearman_ci, stratified_spearman, threshold_sweep)


def test_grouped_bootstrap_wider_than_naive_under_clustering():
    """The whole point of the cluster bootstrap: with strong within-cluster
    correlation it must be much wider than the naive interval, because the
    effective sample size is the number of clusters, not of observations."""
    from stabench.stats import bootstrap_ci
    rng = np.random.default_rng(0)
    n_groups, per = 40, 25
    groups = np.repeat(np.arange(n_groups), per)
    cluster_mean = rng.normal(size=n_groups)
    values = np.repeat(cluster_mean, per) + 0.01 * rng.normal(size=n_groups * per)
    gb = grouped_bootstrap_ci(values, groups, n_boot=400)
    lo, _, hi = bootstrap_ci(values, n_boot=400)
    assert gb["n_groups"] == n_groups
    assert gb["n"] == n_groups * per
    assert (gb["ci95"][1] - gb["ci95"][0]) > 3 * (hi - lo)


def test_grouped_bootstrap_matches_naive_without_clustering():
    """With one observation per group the two must essentially agree."""
    from stabench.stats import bootstrap_ci
    rng = np.random.default_rng(1)
    v = rng.normal(size=500)
    gb = grouped_bootstrap_ci(v, np.arange(500), n_boot=600)
    lo, _, hi = bootstrap_ci(v, n_boot=600)
    assert abs((gb["ci95"][1] - gb["ci95"][0]) - (hi - lo)) < 0.05


def test_paired_bootstrap_detects_and_signs_a_real_difference():
    rng = np.random.default_rng(2)
    base = rng.normal(size=400)
    a, b = base + 0.5, base            # a is larger by a constant
    r = paired_bootstrap_ci(a, b, n_boot=500)
    assert r["diff"] == pytest.approx(0.5, abs=1e-9)
    assert r["ci95"][0] > 0            # pairing makes this unambiguous
    assert r["p_bootstrap"] < 0.05


def test_paired_bootstrap_requires_alignment():
    with pytest.raises(ValueError):
        paired_bootstrap_ci(np.zeros(5), np.zeros(6))


def test_spearman_handles_ties_and_monotone_nonlinearity():
    x = np.array([1.0, 1.0, 2.0, 3.0, 4.0])
    assert np.isfinite(spearman(x, np.array([9.0, 9.0, 5.0, 3.0, 1.0])))
    # perfectly monotone but wildly nonlinear -> rho == 1 where Pearson would not
    z = np.linspace(0.1, 3, 50)
    assert spearman(z, np.exp(8 * z)) == pytest.approx(1.0, abs=1e-9)


def test_spearman_ci_brackets_and_reports_n():
    rng = np.random.default_rng(3)
    x = rng.uniform(0.01, 1, 300)
    y = x ** -1 * np.exp(0.2 * rng.normal(size=300))
    r = spearman_ci(x, y, n_boot=300)
    assert r["n"] == 300
    assert r["ci95"][0] <= r["spearman"] <= r["ci95"][1]
    assert r["spearman"] < -0.8


def test_stratified_and_partial_kill_a_purely_confounded_relationship():
    """If y depends only on a confounder c and x merely correlates with c, the
    raw Spearman is large but the controlled statistics must collapse.  This is
    the plan's §21 requirement made executable."""
    rng = np.random.default_rng(4)
    c = rng.uniform(0, 1, 1200)
    x = c + 0.05 * rng.normal(size=1200)
    y = c ** 2 + 0.02 * rng.normal(size=1200)
    st = stratified_spearman(x, y, c, n_strata=6)
    assert st["overall"] > 0.9
    assert st["pooled_within_strata"] < 0.8          # attenuated
    assert st["attenuation"] > 0.15
    assert partial_spearman(x, y, c)["partial_spearman"] < 0.3


def test_stratified_preserves_a_genuine_relationship():
    """Control must not destroy a real effect that is independent of c."""
    rng = np.random.default_rng(5)
    c = rng.uniform(0, 1, 1200)
    x = rng.uniform(0.01, 1, 1200)
    y = x ** -1 * np.exp(0.1 * rng.normal(size=1200))
    st = stratified_spearman(x, y, c, n_strata=5)
    assert st["pooled_within_strata"] < -0.85
    assert abs(st["attenuation"]) < 0.15


def test_loglog_fit_recovers_a_known_exponent_with_ci_and_r2():
    rng = np.random.default_rng(6)
    x = np.geomspace(1e-3, 1, 800)
    y = 3.0 * x ** -1.7 * np.exp(0.05 * rng.normal(size=800))
    f = loglog_fit(x, y, n_boot=300)
    assert f["slope"] == pytest.approx(-1.7, abs=0.05)
    assert f["ci95"][0] <= f["slope"] <= f["ci95"][1]
    assert f["r2"] > 0.98
    assert f["n"] == 800


def test_loglog_fit_reports_poor_fit_rather_than_hiding_it():
    rng = np.random.default_rng(7)
    x = np.geomspace(1e-2, 1, 400)
    y = np.exp(rng.normal(size=400))          # no relationship at all
    assert loglog_fit(x, y, n_boot=200)["r2"] < 0.2


def test_loglog_fit_honours_and_records_the_range():
    x = np.geomspace(1e-4, 1, 500)
    y = x ** -1.0
    f = loglog_fit(x, y, n_boot=100, fit_range=(1e-2, 1.0))
    assert f["requested_range"] == [1e-2, 1.0]
    assert f["fit_range"][0] >= 1e-2 - 1e-12
    assert f["n"] < 500


def test_conditioned_bins_quantile_is_equal_population_and_log_is_not():
    rng = np.random.default_rng(8)
    s = rng.uniform(1e-3, 1, 1000)
    q = conditioned_bins(s, s * 2, n_bins=5, mode="quantile")
    counts = [b["n"] for b in q["bins"]]
    assert max(counts) - min(counts) <= 2
    lg = conditioned_bins(s, s * 2, n_bins=5, mode="log")
    assert lg["mode"] == "log"
    # every bin must carry the tail quantiles and its own count
    for b in q["bins"]:
        assert {"q0.5", "q0.95", "q0.99", "n"} <= set(b)


def test_conditioned_bins_log_mode_is_safe_without_positive_scores():
    out = conditioned_bins(np.zeros(10), np.ones(10), mode="log")
    assert out["bins"] == [] and "note" in out


def test_threshold_sweep_is_monotone_and_counts_consistently():
    rng = np.random.default_rng(9)
    s = rng.uniform(0, 1, 2000)
    rows = threshold_sweep(s, (0.01, 0.05, 0.1, 0.5))
    fracs = [r["fraction_below"] for r in rows]
    assert fracs == sorted(fracs)
    for r in rows:
        assert r["n_below"] == pytest.approx(r["fraction_below"] * r["n_total"], abs=1)


def test_nan_handling_everywhere():
    v = np.array([1.0, np.nan, 3.0, np.inf, 5.0])
    assert grouped_bootstrap_ci(v, np.arange(5), n_boot=50)["n"] == 3
    assert np.isfinite(spearman(v, np.array([1.0, 2, 3, 4, 5])))
    assert paired_bootstrap_ci(v, v * 2, n_boot=50)["n"] == 3


def _fake_run(root, name, fname, seed, methods, final=True):
    """Write a minimal run directory that seed aggregation will accept."""
    import json
    import os
    d = os.path.join(root, f"{name}-2026010{seed + 1}-000000")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, fname), "w") as f:
        json.dump({"methods": methods}, f)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"name": name, "seed": seed, "final": final,
                   "git": {"commit": "abc", "dirty": False}}, f)
    return d


def test_seed_aggregate_reports_mean_and_seed_std(tmp_path):
    """Three seeds must give mean plus the across-seed std, not a pooled CI."""
    import numpy as np

    from stabench.experiments import seed_aggregate as SA

    vals = {0: 0.4712, 1: 0.4610, 2: 0.4805}
    for s, v in vals.items():
        _fake_run(str(tmp_path), "waymo-retrieval", "waymo_retrieval.json", s,
                  {"no-canon": {"recall1": v}, "hard-pca": {"recall1": v - 0.01}})

    agg = SA.aggregate("waymo_retrieval", out_root=str(tmp_path))
    assert agg["complete"] and agg["seeds_present"] == [0, 1, 2]
    assert agg["seeds_missing"] == []
    rec = agg["methods"]["no-canon"]["recall1"]
    assert rec["n_seeds"] == 3
    arr = np.array(list(vals.values()))
    assert rec["mean"] == pytest.approx(arr.mean())
    # ddof=1: the spread over three seeds, not a within-run bootstrap width.
    assert rec["std"] == pytest.approx(arr.std(ddof=1))
    assert rec["per_seed"] == {"0": vals[0], "1": vals[1], "2": vals[2]}


def test_seed_aggregate_ignores_non_final_runs(tmp_path):
    """A development run must never contribute to a paper-facing aggregate."""
    from stabench.experiments import seed_aggregate as SA

    _fake_run(str(tmp_path), "pcam", "pcam.json", 0, {"m": {"accuracy": 0.8}})
    _fake_run(str(tmp_path), "pcam", "pcam.json", 1, {"m": {"accuracy": 0.9}},
              final=False)

    agg = SA.aggregate("pcam", out_root=str(tmp_path))
    assert agg["seeds_present"] == [0]
    assert 1 in agg["seeds_missing"]
    assert agg["methods"]["m"]["accuracy"]["per_seed"] == {"0": 0.8}


def test_paired_differences_are_taken_within_each_seed(tmp_path):
    """The contrast is formed inside a seed, then summarised across seeds."""
    import numpy as np

    from stabench.experiments import seed_aggregate as SA

    base = {0: 0.50, 1: 0.40, 2: 0.60}
    other = {0: 0.52, 1: 0.41, 2: 0.63}
    for s in (0, 1, 2):
        _fake_run(str(tmp_path), "waymo-retrieval", "waymo_retrieval.json", s,
                  {"no-canon": {"recall1": base[s]},
                   "hard-pca": {"recall1": other[s]}})

    out = SA.paired_within_seed("waymo_retrieval", "no-canon",
                                out_root=str(tmp_path))
    d = out["per_seed"]["hard-pca"]
    diffs = np.array([other[s] - base[s] for s in (0, 1, 2)])
    assert d["_n_seeds"] == 3
    assert d["_mean"] == pytest.approx(diffs.mean())
    assert d["_std"] == pytest.approx(diffs.std(ddof=1))
    # Each seed's own difference is retained, so a seed-dependent sign shows up.
    for s in (0, 1, 2):
        assert d[str(s)] == pytest.approx(other[s] - base[s])
