"""End-to-end smoke tests for the ICLR experiment runners.

Each test runs the real runner in ``quick`` mode against the real cached data
and asserts on the *structure and sanity* of the saved results -- that the
manifest records provenance, that per-example arrays are retained, that
degeneracy scores are in range, and that reported fractions are consistent with
their counts.  This is what catches a pipeline regression that unit tests on
individual functions would miss.

They skip cleanly when the datasets are absent, so a fresh checkout still has a
green suite.
"""
import glob
import json
import os

import numpy as np
import pytest

DATA = os.environ.get("STABENCH_DATA", "data")
WAYMO_CACHE = os.path.join(DATA, "cache", "waymo-2.0.1-validation-vehicle")
SPICE_MAIN = os.path.join(DATA, "spice", "SPICE-2.0.1.hdf5")

has_waymo = bool(glob.glob(os.path.join(WAYMO_CACHE, "*.npz")))
has_spice = os.path.exists(SPICE_MAIN)
needs_waymo = pytest.mark.skipif(not has_waymo, reason="Waymo cache not built")
needs_spice = pytest.mark.skipif(not has_spice, reason="SPICE not downloaded")


def _results(run_dir, fname):
    with open(os.path.join(run_dir, fname)) as f:
        return json.load(f)


def _check_manifest(run_dir):
    """Every run must be traceable: config, seed, git commit, environment."""
    with open(os.path.join(run_dir, "manifest.json")) as f:
        m = json.load(f)
    assert m["config"] and "seed" in m
    assert "commit" in m["git"] and "dirty" in m["git"]
    assert m["env"]["torch"] and "command" in m
    return m


@needs_waymo
def test_waymo_population_quick(tmp_path):
    from stabench.experiments import waymo_population as W
    d = W.run(quick=True, out_root=str(tmp_path), max_observations=2500)
    r = _results(d, "waymo_population.json")
    _check_manifest(d)

    assert r["data"]["n_observations_scored"] > 0
    assert r["data"]["n_tracks"] > 0
    # threshold sweeps must be monotone and internally consistent
    for key in ("threshold_sweep_s_yaw", "threshold_sweep_s_sign",
                "threshold_sweep_s_joint"):
        fr = [row["fraction_below"] for row in r[key]]
        assert fr == sorted(fr)
        for row in r[key]:
            assert row["n_below"] == pytest.approx(
                row["fraction_below"] * row["n_total"], abs=1)
    # s_joint is the min of the two channels, so it can never be larger
    for a, b in zip(r["threshold_sweep_s_joint"], r["threshold_sweep_s_yaw"]):
        assert a["fraction_below"] >= b["fraction_below"] - 1e-9
    # per-track minimum must be at least as likely to be small as per-frame
    for a, b in zip(r["per_track_minimum"]["threshold_sweep"],
                    r["threshold_sweep_s_yaw"]):
        assert a["fraction_below"] >= b["fraction_below"] - 1e-9
    # clustered CI must bracket the point estimate and count tracks not frames
    ci = r["frac_below_0.02_ci_track_clustered"]
    assert ci["ci95"][0] <= ci["mean"] <= ci["ci95"][1]
    assert 0 < ci["n_groups"] <= r["data"]["n_tracks"]

    z = np.load(os.path.join(d, "per_example", "waymo_scores.npz"))
    for k in ("s_yaw", "s_sign", "s_joint"):
        v = z[k]
        assert v.size == r["data"]["n_observations_scored"]
        assert np.all((v >= 0) & (v <= 1))
    assert z["track_id"].size == z["s_yaw"].size


@needs_waymo
def test_waymo_sensitivity_quick(tmp_path):
    from stabench.experiments import waymo_sensitivity as W
    d = W.run(quick=True, out_root=str(tmp_path), max_observations=192)
    r = _results(d, "waymo_sensitivity.json")
    _check_manifest(d)
    ms = {k: v for k, v in r["methods"].items() if not k.startswith("_")}
    assert ms
    for name, e in ms.items():
        rkey = next(k for k in e if k.startswith("r="))
        m = e[rkey]
        # quantiles must be ordered, and every channel conditioned on
        assert m["median"] <= m["p95"] <= m["p99"] <= m["max"] + 1e-9
        assert {"s_yaw", "s_sign", "s_joint"} <= set(m["channels"])
        for c in m["channels"].values():
            assert -1.0 <= c["spearman_with_inv_s"]["spearman"] <= 1.0
    # no-canon is the stability reference: its sensitivity should be ~1
    if "no-canon" in ms:
        rkey = next(k for k in ms["no-canon"] if k.startswith("r="))
        assert ms["no-canon"][rkey]["median"] == pytest.approx(1.0, abs=0.2)
    assert "_restart_convergence" in r["methods"]


@needs_waymo
def test_waymo_temporal_quick(tmp_path):
    from stabench.experiments import waymo_temporal as W
    d = W.run(quick=True, out_root=str(tmp_path), max_tracks=40,
              n_case_studies=2)
    r = _results(d, "waymo_temporal.json")
    _check_manifest(d)
    assert r["data"]["n_tracks"] > 0 and r["data"]["n_steps"] > 0
    hard = r["yaw-hard-pca"]
    # a wrapped angular increment cannot exceed 180 degrees
    assert hard["delta_deg"]["max"] <= 180.0 + 1e-6
    assert hard["delta_deg"]["median"] <= hard["delta_deg"]["p99"]
    rates = [hard["jump_rates"][f">{t}deg"]["rate"]
             for t in (30.0, 60.0, 90.0, 150.0)]
    assert rates == sorted(rates, reverse=True)      # monotone in threshold
    # the motion control must be present and its correlation bounded
    mc = hard["motion_control"]
    assert -1.0 <= mc["spearman(canonical_delta, gt_heading_delta)"]["spearman"] <= 1.0
    # case studies and refinement tests must actually be produced
    assert r["refinement_summary"]["n_tested"] >= 1
    for t in r["refinement_tests"]:
        assert t["verdict"].split()[0] in ("jump", "steep_continuous", "smooth")
        assert len(t["per_resolution"]) >= 3
    assert r["case_study_figures"]
    for f in r["case_study_figures"]:
        assert os.path.exists(os.path.join(d, "figures", f))


@needs_spice
def test_spice_population_quick(tmp_path):
    from stabench.experiments import spice_population as S
    d = S.run(quick=True, out_root=str(tmp_path))
    r = _results(d, "spice_population.json")
    _check_manifest(d)
    assert r["n_conformers"] > 0 and r["n_molecules"] > 0
    # the population-weighted sweep is the headline and must be monotone
    fr = [x["fraction_below"]
          for x in r["threshold_sweep_s_pca_population_weighted"]]
    assert fr == sorted(fr)
    assert all(x["n_effective"] > 0
               for x in r["threshold_sweep_s_pca_population_weighted"])
    # strata must partition and be reported separately
    assert {"all", "polyatomic_noncollinear",
            "polyatomic_ge10_atoms"} <= set(r["strata"])
    # collinear molecules are exactly degenerate, never merely near it
    coll = r["strata"].get("collinear_exact_stabilizer", {})
    if coll.get("n"):
        assert coll["median_s_pca"] < 1e-6
    ch = r["channel_analysis"]
    assert ch["frac_s23_exactly_zero"] >= ch["frac_s12_exactly_zero"]


@needs_spice
def test_spice_energy_force_quick_pes(tmp_path):
    from stabench.experiments import spice_energy_force as S
    d = S.run(quick=True, scope="pes", out_root=str(tmp_path))
    r = _results(d, "spice_energy_force.json")
    _check_manifest(d)
    # trivial baselines must be recorded so a null can never look like a result
    b = r["trivial_baselines"]
    assert b["force_mae_predict_zero"] > 0 and b["energy_mae_predict_zero"] > 0
    ok = {k: v for k, v in r["methods"].items() if "error" not in v}
    assert ok
    for name, e in ok.items():
        assert "beats_trivial_baseline" in e
        bt = e["beats_trivial_baseline"]
        assert bt["force_mae_ratio_to_trivial"] == pytest.approx(
            e["force"]["mae"] / b["force_mae_predict_zero"], rel=1e-6)
        assert e["force"]["mae"] >= 0 and e["energy"]["mae"] >= 0
        assert e["n_group_evals"] >= 1


def test_artifacts_and_final_report_run_without_any_results(tmp_path):
    """Both must degrade gracefully: a missing experiment is reported as not run,
    never silently omitted or invented."""
    from stabench.experiments import final_report, paper_artifacts
    produced = paper_artifacts.build(out_root=str(tmp_path),
                                     report_dir=str(tmp_path / "art"),
                                     verbose=False)
    assert produced["sources"] == {}
    p = final_report.build(out_root=str(tmp_path),
                           path=str(tmp_path / "r.md"))
    text = open(p).read()
    assert "Not yet run" in text
    # the null-findings section must never be dropped
    assert "Null and unexpected findings" in text
    assert "deliberately not empty" in text


def test_every_experiment_is_importable_and_exposed():
    """A runner that is implemented but not wired into the CLI is invisible."""
    from stabench import experiments as X
    import stabench.run as R
    for name in ("waymo_population", "waymo_sensitivity", "waymo_temporal",
                 "waymo_retrieval", "spice_population", "spice_energy_force",
                 "paper_artifacts", "final_report"):
        assert hasattr(X, name), name
        assert callable(getattr(X, name).run)
    doc = R.main.__module__
    text = open(R.__file__).read()
    for cmd in ("waymo-population", "waymo-sensitivity", "waymo-temporal",
                "waymo-retrieval", "spice-population", "spice-energy-force",
                "artifacts", "final-report", "waymo-cache", "waymo-check"):
        assert f'"{cmd}"' in text, cmd


def test_stopping_conditions_report_all_plan_items(tmp_path):
    """The completion gate must enumerate every condition, met or not."""
    from stabench.experiments import validate_results as V

    out = V.check_stopping_conditions(out_root=str(tmp_path))
    assert len(out) == len(V.STOPPING_CONDITIONS)
    # With an empty run root, run-backed conditions cannot be satisfied.
    by_msg = {f.message: f for f in out}
    seeded = [m for m in by_msg if "seeds 0,1,2" in m]
    assert seeded and by_msg[seeded[0]].level == "WARN"
    # Every entry is rendered as a checkbox so the report reads as a checklist.
    assert all(f.message.startswith(("[x] ", "[ ] ")) for f in out)


def test_stopping_conditions_detect_a_dirty_final_run(tmp_path):
    """A run recorded from a dirty tree must fail the clean-commit condition."""
    import json

    from stabench.experiments import validate_results as V

    d = tmp_path / "waymo-population-vehicle-20260101-000000"
    d.mkdir()
    (d / "waymo_population.json").write_text("{}")
    (d / "manifest.json").write_text(json.dumps(
        {"name": "waymo-population-vehicle", "seed": 0, "final": True,
         "git": {"commit": "abc", "dirty": True}}))

    out = V.check_stopping_conditions(out_root=str(tmp_path))
    clean = [f for f in out if "clean commit" in f.message][0]
    assert clean.level == "WARN"
    assert "waymo_population" in clean.message


def test_dissociation_paragraph_reads_the_ordering_off_the_data():
    """The risk-difference ordering must be derived, never assumed.

    An earlier draft asserted that the risk difference reorders the classes to
    agree with the population geometry.  It does not -- vehicles lead on both
    the ratio and the difference -- so the sentence has to be generated from
    the stored estimates and must flip when they do.
    """
    import re

    from stabench.experiments import final_deliverables as FD

    def arm(near, far, rr, rd):
        return {"yaw-hard-pca": {"clustered_intervals": {"s_sign": {
            "P(>90)|near": {"mean": near}, "P(>90)|far": {"mean": far},
            "risk_ratio": {"estimate": rr, "ci95": [rr - 0.1, rr + 0.1]},
            "risk_difference": {"estimate": rd, "ci95": [rd - 0.01, rd + 0.01]},
        }}}}

    veh = arm(0.43, 0.0495, 8.695, 0.381)

    # As observed: the difference agrees with the ratio.
    txt = FD.dissociation(veh, arm(0.4575, 0.193, 2.370, 0.264))
    assert "orders the classes as the ratio does" in txt

    # Hypothetical: a larger pedestrian difference must flip the wording.
    txt2 = FD.dissociation(veh, arm(0.90, 0.193, 2.370, 0.707))
    assert "orders the classes the other way" in txt2

    # Neither version may claim the ratio understates a weaker effect.
    for t in (txt, txt2):
        assert "weaker effect" not in t
        assert re.search(r"separate quantities", t)


def _write_run(root, name, fname, payload, seed=0, final=True):
    """Minimal run directory the section builders will read."""
    import json
    import os
    d = os.path.join(root, f"{name}-20260101-000000")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, fname), "w") as f:
        json.dump(payload, f)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"name": name, "seed": seed, "final": final,
                   "git": {"commit": "abc", "dirty": False}}, f)
    return d


def _pop(gap_002, sign_002):
    def sweep(v):
        return [{"threshold": 0.02, "fraction_below": v}]
    return {"data": {"n_observations": 100, "n_tracks": 10},
            "threshold_sweep_s_yaw": sweep(gap_002),
            "threshold_sweep_s_sign": sweep(sign_002),
            "threshold_sweep_s_joint": sweep(sign_002)}


def _sens(gap_tail, sign_tail):
    def ch(t):
        return {"tail_ratio_p99": {"ratio": t, "low_bin": 10.0 * t,
                                   "high_bin": 10.0, "low_bin_n": 100,
                                   "high_bin_n": 100,
                                   "low_bin_score_median": 0.01,
                                   "high_bin_score_median": 0.9},
                "spearman_with_inv_s": {"spearman": 0.5},
                "bins_log": {"bins": []}}
    return {"data": {"n_observations": 100},
            "methods": {"yaw-hard-pca": {
                "r=0.05": {}, "r=0.2": {
                    "median": 1.0, "p95": 1.1, "p99": 1.2, "max": 9.0,
                    "channels": {"s_yaw": ch(gap_tail), "s_sign": ch(sign_tail),
                                 "s_joint": ch(sign_tail)}},
                "r=0.8": {},
            }}}


def test_eigengap_verdict_is_no_when_sign_channel_stays_dominant(tmp_path):
    """The hypothesis pedestrians were added to test must be answered, not assumed."""
    from stabench.experiments import sections as SEC

    root = str(tmp_path)
    _write_run(root, "waymo-population-vehicle", "waymo_population.json",
               _pop(0.0002, 0.027))
    _write_run(root, "waymo-population-pedestrian", "waymo_population.json",
               _pop(0.001, 0.053))
    _write_run(root, "waymo-sensitivity-vehicle", "waymo_sensitivity.json",
               _sens(82.0, 121.0))
    _write_run(root, "waymo-sensitivity-pedestrian", "waymo_sensitivity.json",
               _sens(1.15, 24.4))

    txt = SEC.eigengap_activation(root)
    assert "**Verdict: no.**" in txt
    # the mass shift is real and must be stated, not buried
    assert "5.0x more mass" in txt
    # and the diagnostic-value reversal must be drawn out
    assert "remove the protection" in txt


def test_eigengap_verdict_reports_the_mass_shift_it_measures(tmp_path):
    """A pedestrian eigengap mass exceeding the sign channel must not read 'no'."""
    from stabench.experiments import sections as SEC

    root = str(tmp_path)
    _write_run(root, "waymo-population-vehicle", "waymo_population.json",
               _pop(0.0002, 0.027))
    # hypothetical world where pedestrians really do populate the eigengap
    _write_run(root, "waymo-population-pedestrian", "waymo_population.json",
               _pop(0.40, 0.05))
    _write_run(root, "waymo-sensitivity-vehicle", "waymo_sensitivity.json",
               _sens(82.0, 121.0))
    _write_run(root, "waymo-sensitivity-pedestrian", "waymo_sensitivity.json",
               _sens(90.0, 24.4))

    txt = SEC.eigengap_activation(root)
    # The verdict must flip with the data, not be hardcoded.
    assert "**Verdict: yes.**" in txt
    assert "**Verdict: no.**" not in txt
    assert "has become the empirically active one" in txt
    # and it must never assert that the sign channel is still dominant here
    assert "more populated than the eigengap" not in txt


def test_pose_space_section_reports_both_spaces_and_the_radius(tmp_path):
    """Object and pose columns must be read at one named radius."""
    from stabench.experiments import sections as SEC

    root = str(tmp_path)
    payload = _sens(82.0, 121.0)
    payload["methods"]["yaw-hard-pca"]["pose_sensitivity[r=0.2]"] = {
        "median": 0.34, "p95": 1.6, "p99": 4.5, "max": 900.0,
        "max_pose_change_deg": 180.0,
        "channels": payload["methods"]["yaw-hard-pca"]["r=0.2"]["channels"]}
    _write_run(root, "waymo-sensitivity-vehicle", "waymo_sensitivity.json",
               payload)

    txt = SEC.pose_space(root)
    assert "object p50" in txt and "pose p50" in txt
    assert "r = 0.2" in txt          # the radius is named, not implied
    assert "s_joint" in txt          # all three channels present
    # the angle ceiling is distinguished from the rate
    assert "max pose change" in txt


def test_placeholder_dashes_in_prose_are_a_failure(tmp_path):
    """A report must not state a result it could not read.

    The confounder section once shipped reading "median ratio -x" directly
    above the conclusion that the effect was not a sparsity artefact.
    """
    from stabench.experiments import validate_results as V

    p = tmp_path / "bad.md"
    p.write_text(
        "# r\n\n"
        "1. **Stratified** ... median ratio -x.\n"
        "2. **Matched** cohort at - versus - median points.\n"
        "3. **Residualised**: Spearman = -, and - after removing.\n\n"
        "| method | value |\n|---|---|\n| a | - |\n\n"
        "The class effect is therefore not a sparsity artefact.\n")

    f = V.check_placeholder_values([str(p)])[0]
    assert f.level == "FAIL"
    assert "unfilled value" in f.message
    # A dash inside a table row means "not applicable" and must not trip it.
    good = tmp_path / "good.md"
    good.write_text("# r\n\n| method | value |\n|---|---|\n| a | - |\n\nFine.\n")
    assert V.check_placeholder_values([str(good)])[0].level == "OK"


def test_heavy_tail_prose_is_checked_against_the_named_method(tmp_path):
    """The check must read the row of the method the prose names.

    Taking the max over the whole section passed a section that claimed a heavy
    tail for finite-frame(K=4) while its own row showed 0.989, because a
    different method's row held 5.7.
    """
    import stabench.experiments.validate_results as V

    p = tmp_path / "a2.md"
    p.write_text(
        "## A2 -- Sensitivity localisation\n\n"
        "| method | p50 | p95 | p99 |\n|---|---|---|---|\n"
        "| yaw-relaxed-sign(t=0.05) | 1.001 | 2.33 | 5.738 |\n"
        "| finite-frame(K=4) | 0.9882 | 0.9887 | 0.9891 |\n\n"
        "Note `finite-frame(K=4)`: flat at p50/p95 but a heavy p99 tail.\n")

    orig = V.GENERATED
    V.GENERATED = {str(p): None}
    try:
        fs = V.check_prose_vs_tables()
    finally:
        V.GENERATED = orig
    fails = [f for f in fs if f.level == "FAIL"]
    assert fails, "a contradicted per-method claim must fail"
    assert "finite-frame(K=4)" in fails[0].message
    assert "0.989" in fails[0].message


def test_paired_object_pose_uses_equal_bin_counts():
    """The paired comparison must not compare unequal samples."""
    from stabench.experiments import sections as SEC

    D = SEC.paired_object_pose()
    if not D:
        import pytest as _p
        _p.skip("sensitivity runs with per-example arrays not present")
    for cls, rec in D.items():
        counts = {c["n_bin"] for c in rec["channels"].values()}
        assert len(counts) == 1, f"{cls}: unequal bin counts {counts}"
        assert rec["n"] <= rec["n_full"]
        for ch, c in rec["channels"].items():
            # both spaces read on the same n, so ratios are comparable
            assert c["object_ratio"] > 0 and c["pose_ratio"] > 0


def test_confounder_conclusion_is_gated_on_available_controls(tmp_path):
    """A missing control must weaken the conclusion, not be papered over."""
    import json

    from stabench.experiments import sections as SEC

    root = str(tmp_path)
    _write_run(root, "waymo-population-vehicle", "waymo_population.json",
               _pop(0.0002, 0.027))
    _write_run(root, "waymo-population-pedestrian", "waymo_population.json",
               _pop(0.001, 0.053))
    # class comparison with ONLY the stratified control populated
    _write_run(root, "waymo-class-comparison", "waymo_class_comparison.json",
               {"confounder_controls": {
                   "stratified_verdict": {"n_strata": 9,
                                          "n_strata_pedestrian_closer": 9,
                                          "median_ratio_across_strata": 5.27},
                   "matched": {}, "residualised": {}}})

    txt = SEC.vehicle_vs_pedestrian(root)
    assert "median ratio 5.27x" in txt
    assert "**Qualified:**" in txt
    # The claim must be explicitly declined, not asserted.
    assert "is not made here" in txt
    assert "All three controls agree" not in txt
    assert "therefore not a sparsity artefact" not in txt

    # With all three present, the full conclusion is allowed.
    _write_run(root, "waymo-class-comparison-b",
               "waymo_class_comparison.json",
               {"confounder_controls": {
                   "stratified_verdict": {"n_strata": 9,
                                          "n_strata_pedestrian_closer": 9,
                                          "median_ratio_across_strata": 5.27},
                   "matched": {"n_pairs": 10, "vehicle_median_s_yaw": 0.7,
                               "pedestrian_median_s_yaw": 0.5,
                               "vehicle_median_points": 34,
                               "pedestrian_median_points": 34,
                               "vehicle_median_range": 41.0,
                               "pedestrian_median_range": 41.0,
                               "threshold_sweep": {
                                   "vehicle": [{"threshold": 0.05,
                                                "fraction_below": 0.001}],
                                   "pedestrian": [{"threshold": 0.05,
                                                   "fraction_below": 0.006}]}},
                   "residualised": {
                       "spearman(class, s_yaw)": {
                           "spearman": -0.357, "ci95": [-0.374, -0.336],
                           "n": 100, "n_groups": 10},
                       "partial_spearman(class, s_yaw | points, range)": {
                           "partial_spearman": -0.355}}}})
    txt2 = SEC.vehicle_vs_pedestrian(root)
    assert "All three controls agree" in txt2
    assert "**Qualified:**" not in txt2


def test_manuscript_number_check_fails_on_a_stale_claim():
    """The check must be able to fail, or it is not a check.

    An earlier version compared report numbers against a bag of every float in
    every stored JSON. It reported 100% coverage and passed deliberately
    fabricated values, because with that many stored numbers almost anything
    finds a match. This version resolves each claim to the specific stored
    quantity it asserts.
    """
    from stabench.experiments import validate_results as V

    ok = [("true collapse fraction", 0.084,
           lambda: V._collapse_fraction("yaw-relaxed-sign(t=0.05)"), 4)]
    bad = [("fabricated collapse fraction", 0.5,
            lambda: V._collapse_fraction("yaw-relaxed-sign(t=0.05)"), 4)]

    got_ok = V.check_manuscript_numbers(claims=ok)[0]
    got_bad = V.check_manuscript_numbers(claims=bad)[0]
    if got_ok.level == "WARN":
        import pytest as _p
        _p.skip("sensitivity run absent")
    assert got_ok.level == "OK"
    assert got_bad.level == "FAIL"
    assert "0.5" in got_bad.message


def test_every_registered_claim_resolves():
    """A claim whose resolver silently returns nothing proves nothing."""
    from stabench.experiments import validate_results as V

    findings = V.check_manuscript_numbers()
    assert findings
    unresolved = [f for f in findings if f.level == "WARN"]
    fails = [f for f in findings if f.level == "FAIL"]
    assert not fails, f"stale prose numbers: {[f.message for f in fails]}"
    # Unresolvable claims are permitted only when the run is genuinely absent.
    for f in unresolved:
        assert "unavailable" in f.message or "could not resolve" in f.message
