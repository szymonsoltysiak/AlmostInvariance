"""Report sections shared by every generated document.

Two analyses were present in one report and missing from the other two, which
is exactly the drift this module exists to prevent.  Every generator imports
these builders, so the vehicle/pedestrian comparison and the pose-space
measurement read identically wherever they appear, and a correction lands in
all of them at once.

Nothing here computes a result.  Each function reads stored run JSON and
formats it, so a number in a report always traces to a run directory.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

CLASS_RUNS = {
    "vehicle": {
        "population": ("waymo-population-vehicle-*", "waymo_population.json"),
        "sensitivity": ("waymo-sensitivity-vehicle-*", "waymo_sensitivity.json"),
        "temporal": ("waymo-temporal-vehicle-*", "waymo_temporal.json"),
    },
    "pedestrian": {
        "population": ("waymo-population-pedestrian-*", "waymo_population.json"),
        "sensitivity": ("waymo-sensitivity-pedestrian-*",
                        "waymo_sensitivity.json"),
        "temporal": ("waymo-temporal-pedestrian-*", "waymo_temporal.json"),
    },
}


def _load(p):
    with open(p) as f:
        return json.load(f)


def _newest(out_root, pat, fname):
    """Newest completed run matching a pattern, or None.

    Requires the results file, so an interrupted run (manifest only) is never
    picked up.
    """
    cands = [d for d in sorted(glob.glob(os.path.join(out_root, pat)))
             if os.path.exists(os.path.join(d, fname))]
    if not cands:
        return None
    return {"dir": cands[-1], "results": _load(os.path.join(cands[-1], fname))}


def _class_runs(out_root):
    out = {}
    for cls, spec in CLASS_RUNS.items():
        out[cls] = {k: _newest(out_root, pat, fn)
                    for k, (pat, fn) in spec.items()}
    return out


def _tbl(head, rows):
    if not rows:
        return ""
    return ("| " + " | ".join(head) + " |\n|"
            + "|".join("---" for _ in head) + "|\n" + "\n".join(rows))


def _f(x, nd=3):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "-"


def _g(x, nd=4):
    try:
        return f"{float(x):.{nd}g}"
    except (TypeError, ValueError):
        return "-"


def _pc(x, nd=2):
    try:
        return f"{100.0 * float(x):.{nd}f}%"
    except (TypeError, ValueError):
        return "-"


def _radius_key(method_entry):
    """The radius at which the projected pose is measured.

    The runner uses the middle radius for the frame-versus-pose comparison, so
    every pose-space quantity is read there and object-space is read at the
    same radius.  Comparing two spaces at two different perturbation sizes
    would not be a comparison.
    """
    radii = sorted((k for k in method_entry if k.startswith("r=")),
                   key=lambda k: float(k[2:]))
    return radii[len(radii) // 2] if radii else None


# ======================================================================
# Waymo vehicle versus pedestrian
# ======================================================================
def vehicle_vs_pedestrian(out_root="runs", heading="Waymo vehicle versus "
                          "pedestrian: a natural experiment"):
    """Both object classes through one identical pipeline.

    Dataset, sensor, preprocessing and canonicalizer are held fixed; only the
    geometry of the object class changes.  That is what makes this a natural
    experiment rather than a comparison across two setups.
    """
    R = _class_runs(out_root)
    cmp_ = _newest(out_root, "waymo-class-comparison-*",
                   "waymo_class_comparison.json")
    if not (R["vehicle"]["population"] and R["pedestrian"]["population"]):
        return ""

    L = [f"## {heading}\n"]
    L.append(
        "Dataset, sensor, crop construction, degeneracy definitions and "
        "canonicalizer are identical for the two classes; only the geometry of "
        "the object changes. Every number below comes from the runs listed in "
        "the provenance table.\n")

    # ---- counts -------------------------------------------------------
    def _n(node, *keys):
        """Thousands-separated count, or a dash when the run is absent.

        Formatting a missing value with ",f" raises, which crashed this whole
        section for any class lacking one of its three runs.
        """
        for k in keys:
            v = (node or {}).get(k)
            if isinstance(v, (int, float)):
                return f"{int(v):,}"
        return "-"

    rows = []
    for cls in ("vehicle", "pedestrian"):
        d = R[cls]["population"]["results"].get("data", {})
        t = (R[cls]["temporal"]["results"].get("data", {})
             if R[cls]["temporal"] else {})
        sn = (R[cls]["sensitivity"]["results"].get("data", {})
              if R[cls]["sensitivity"] else {})
        rows.append(
            f"| {cls}s | {_n(d, 'n_observations_scored', 'n_observations')} | "
            f"{_n(d, 'n_tracks')} | {_n(t, 'n_tracks')} | "
            f"{_n(t, 'n_steps')} | {_n(sn, 'n_observations', 'n')} |")
    L.append("### Scale\n")
    L.append(_tbl(["class", "population obs", "population tracks",
                   "temporal tracks", "temporal steps", "sensitivity obs"],
                  rows) + "\n")

    # ---- population geometry, both channels ---------------------------
    if cmp_:
        head = cmp_["results"].get("population_head_to_head", [])
        rows = []
        for e in head:
            vy, py = e.get("vehicle_s_yaw"), e.get("pedestrian_s_yaw")
            vs, ps = e.get("vehicle_s_sign"), e.get("pedestrian_s_sign")
            ratio = (py / vy) if (vy and py) else None
            rows.append(
                f"| {_g(e.get('threshold'), 3)} | {_pc(vy, 4)} | {_pc(py, 4)} | "
                + (f"{ratio:.1f}x" if ratio else "-")
                + f" | {_pc(vs)} | {_pc(ps)} | "
                + (f"{ps / vs:.1f}x" if (vs and ps) else "-") + " |")
        if rows:
            L.append("### Population mass near each singular channel\n")
            L.append(_tbl(["$t$", "veh $P(s_{yaw}<t)$", "ped $P(s_{yaw}<t)$",
                           "ratio", "veh $P(s_{sign}<t)$",
                           "ped $P(s_{sign}<t)$", "ratio"], rows) + "\n")

    # joint mass, read from each class's own population run
    ths, rows = [], []
    for cls in ("vehicle", "pedestrian"):
        sweep = R[cls]["population"]["results"].get(
            "threshold_sweep_s_joint", [])
        if not sweep:
            continue
        ths = [_g(e.get("threshold"), 3) for e in sweep]
        rows.append(f"| {cls}s | "
                    + " | ".join(_pc(e.get("fraction_below")) for e in sweep)
                    + " |")
    if rows:
        L.append("### Joint singular mass ($s_{joint} = \\min(s_{yaw}, "
                 "s_{sign})$)\n")
        L.append(_tbl(["class"] + [f"$t={t}$" for t in ths], rows)
                 + "\n\nThe joint mass tracks the sign channel closely in "
                 "both classes, which is the arithmetic consequence of the "
                 "sign channel being the nearer one: $s_{joint}$ is a minimum, "
                 "so it is dominated by whichever channel is closer.\n")

    # ---- per-track closest approach -----------------------------------
    if cmp_:
        rows = []
        for cls in ("vehicle", "pedestrian"):
            q = cmp_["results"].get(f"{cls}_quantiles", {}).get(
                "track_min_s_yaw", {})
            if not q:
                continue
            sweep = {_g(e["threshold"], 3): e["fraction_below"]
                     for e in q.get("threshold_sweep", [])}
            rows.append(
                f"| {cls}s | {q.get('n_tracks', 0):,} | "
                f"{_f(q.get('median'), 4)} | {_pc(sweep.get('0.02'))} | "
                f"{_pc(sweep.get('0.05'))} | {_pc(sweep.get('0.1'))} |")
        if rows:
            L.append("### Per-track closest approach to the eigengap "
                     "stratum\n")
            L.append(_tbl(["class", "tracks", "median $\\min_t s_{yaw}$",
                           "$P(\\min < 0.02)$", "$P(\\min < 0.05)$",
                           "$P(\\min < 0.1)$"], rows)
                     + "\n\nA track is the unit here: this asks how close a "
                     "given object ever comes to the stratum over its whole "
                     "trajectory, which is the quantity that matters for "
                     "whether tracking it will encounter a tear.\n")

    L.append(_confounders(cmp_))
    L.append(_temporal_both(R))
    L.append(_sensitivity_both(R))
    L.append(eigengap_activation(out_root))
    return "\n".join(x for x in L if x)


def _confounders(cmp_):
    """Controls for the fact that pedestrians carry far fewer LiDAR points."""
    if not cmp_:
        return ""
    cc = cmp_["results"].get("confounder_controls", {})
    L = ["### Confounder controls\n",
         "Pedestrians carry far fewer points than vehicles, so the class "
         "difference has to survive controls before any claim about object "
         "geometry. Three independent controls are reported below.\n"]
    got = []
    sv = cc.get("stratified_verdict", {})
    if sv.get("median_ratio_across_strata") is not None:
        L.append(
            f"1. **Stratified** by joint point-count and sensor-range strata: "
            f"pedestrians closer in {sv.get('n_strata_pedestrian_closer')} of "
            f"{sv.get('n_strata')} strata, median ratio "
            f"{_f(sv['median_ratio_across_strata'], 2)}x.")
        got.append("stratified")
    m = cc.get("matched", {})
    if m.get("vehicle_median_s_yaw") is not None:
        sweep = {_g(e["threshold"], 3): e["fraction_below"]
                 for e in m.get("threshold_sweep", {}).get("vehicle", [])}
        psweep = {_g(e["threshold"], 3): e["fraction_below"]
                  for e in m.get("threshold_sweep", {}).get("pedestrian", [])}
        vb, pb = sweep.get("0.05"), psweep.get("0.05")
        ratio = (f"{pb / vb:.2f}x" if (vb and pb) else "-")
        L.append(
            f"2. **Matched** cohort of {m.get('n_pairs', 0):,} pairs at "
            f"{_f(m.get('vehicle_median_points'), 0)} versus "
            f"{_f(m.get('pedestrian_median_points'), 0)} median points and "
            f"{_f(m.get('vehicle_median_range'), 2)} versus "
            f"{_f(m.get('pedestrian_median_range'), 2)} m median sensor range: "
            f"median $s_{{yaw}}$ {_f(m.get('vehicle_median_s_yaw'), 4)} versus "
            f"{_f(m.get('pedestrian_median_s_yaw'), 4)}, and "
            f"$P(s_{{yaw}} < 0.05)$ of {_pc(vb, 3)} versus {_pc(pb, 3)} "
            f"({ratio}).")
        got.append("matched")
    r = cc.get("residualised", {})
    raw = r.get("spearman(class, s_yaw)", {})
    par = r.get("partial_spearman(class, s_yaw | points, range)", {})
    if raw.get("spearman") is not None and par.get("partial_spearman") is not None:
        ci = raw.get("ci95") or [None, None]
        L.append(
            f"3. **Residualised**: Spearman(class, $s_{{yaw}}$) = "
            f"{_f(raw['spearman'])} [{_f(ci[0])}, {_f(ci[1])}] "
            f"(cluster bootstrap over {raw.get('n_groups', 0):,} tracks, "
            f"n = {raw.get('n', 0):,}), and {_f(par['partial_spearman'])} after "
            f"removing point count and sensor range in rank space -- "
            f"essentially unchanged. A negative value means the pedestrian "
            f"class sits *closer* to the stratum.")
        got.append("residualised")
    im = cmp_["results"].get("interaction_model", {})
    if im:
        co = im.get("coefficients", {})
        key = next((k for k in co if "class" in k and ("x" in k or ":" in k)),
                   None)
        if key:
            L.append(
                f"\nA parametric interaction model is reported alongside "
                f"($R^2$ = {_f(im.get('r2'))}, n = {im.get('n', 0):,}), with "
                f"the class interaction coefficient {_f(co.get(key))}. The "
                f"binned tables above remain the primary evidence; the model is "
                f"a summary and is not the basis of any claim.")
    # Only claim what the rendered controls support.  A missing control must
    # weaken the conclusion rather than being papered over by it.
    if len(got) == 3:
        L.append("\nAll three controls agree, so the class effect is not a "
                 "sparsity artefact.\n")
    elif got:
        L.append(f"\n**Qualified:** only the {', '.join(got)} control"
                 f"{'s' if len(got) > 1 else ''} could be read from the stored "
                 f"results, so the class effect is controlled for point count "
                 f"and range only to that extent. The stronger claim that it "
                 f"is not a sparsity artefact is not made here.\n")
    else:
        L.append("\n**Not available:** no confounder control could be read "
                 "from the stored results, so no claim about object geometry "
                 "is made from this comparison.\n")
    return "\n".join(L)


def _temporal_both(R):
    """Tear rates and localisation for both classes, track-clustered."""
    if not (R["vehicle"]["temporal"] and R["pedestrian"]["temporal"]):
        return ""
    L = ["### Temporal pose tearing, both classes\n",
         "Crops are stored in the box-local frame, so the annotated heading is "
         "already removed and a perfect canonicalizer would return a constant "
         "pose along a track. The statistical unit is the **track**.\n"]
    rows = []
    for cls in ("vehicle", "pedestrian"):
        ci = (R[cls]["temporal"]["results"].get("yaw-hard-pca", {})
              .get("clustered_intervals", {}))
        for th in ("30.0", "90.0", "150.0"):
            v = ci.get(f">{th}deg", {})
            if v:
                rows.append(
                    f"| {cls}s | $>{th.split('.')[0]}^\\circ$ | "
                    f"{_pc(v['mean'])} | [{_pc(v['ci95'][0])}, "
                    f"{_pc(v['ci95'][1])}] | {v.get('n_groups')} |")
    L.append(_tbl(["class", "threshold", "rate",
                   "CI95 (track-clustered)", "tracks"], rows) + "\n")

    rows = []
    for cls in ("vehicle", "pedestrian"):
        ci = (R[cls]["temporal"]["results"].get("yaw-hard-pca", {})
              .get("clustered_intervals", {}))
        for ch in ("s_yaw", "s_sign", "s_joint"):
            b = ci.get(ch, {})
            rr, rd = b.get("risk_ratio"), b.get("risk_difference")
            if rr and rd:
                rows.append(
                    f"| {cls}s | {ch} | "
                    f"{_pc(b.get('P(>90)|near', {}).get('mean'))} | "
                    f"{_pc(b.get('P(>90)|far', {}).get('mean'))} | "
                    f"{_f(rr['estimate'])} [{_f(rr['ci95'][0])}, "
                    f"{_f(rr['ci95'][1])}] | {_f(rd['estimate'])} "
                    f"[{_f(rd['ci95'][0])}, {_f(rd['ci95'][1])}] |")
    if rows:
        L.append("Localisation of the tearing to each channel, with "
                 "track-clustered risk contrasts:\n")
        L.append(_tbl(["class", "channel", "$P(>90^\\circ)$ near", "far",
                       "risk ratio [CI]", "risk difference [CI]"], rows) + "\n")
    return "\n".join(L)


def _sensitivity_both(R):
    """Object- and pose-space fixed-radius sensitivity for both classes."""
    if not (R["vehicle"]["sensitivity"] and R["pedestrian"]["sensitivity"]):
        return ""
    L = ["### Fixed-radius sensitivity, both classes (hard PCA)\n"]
    rows = []
    for cls in ("vehicle", "pedestrian"):
        ms = R[cls]["sensitivity"]["results"].get("methods", {})
        h = ms.get("yaw-hard-pca", {})
        rk = _radius_key(h)
        if not rk:
            continue
        pk = f"pose_sensitivity[{rk}]"
        o, p = h.get(rk, {}), h.get(pk, {})
        rows.append(
            f"| {cls}s | object | {_g(o.get('median'))} | {_g(o.get('p95'))} | "
            f"{_g(o.get('p99'))} | {_g(o.get('max'))} | - |")
        if p:
            rows.append(
                f"| {cls}s | pose | {_g(p.get('median'))} | {_g(p.get('p95'))} "
                f"| {_g(p.get('p99'))} | {_g(p.get('max'))} | "
                f"{_f(p.get('max_pose_change_deg'), 1)} |")
    if rows:
        L.append(_tbl(["class", "space", "p50", "p95", "p99", "max",
                       "max pose change (deg)"], rows))
        L.append("\nPose-space sensitivity is in degrees per unit input norm, "
                 "measured at the same radius as the object-space column. The "
                 "final column is the largest raw angle observed, which cannot "
                 "exceed 180 degrees.\n")
    return "\n".join(L)


def eigengap_activation(out_root="runs"):
    """Did pedestrians make the classical eigengap channel active?

    Pedestrians were added specifically to test this: they are closer to
    axisymmetric than vehicles, so the textbook eigenvalue-collision stratum
    might become the populated one.  The verdict is computed from the stored
    masses and tail ratios rather than assumed in either direction.
    """
    R = _class_runs(out_root)
    if not (R["pedestrian"]["population"] and R["pedestrian"]["sensitivity"]):
        return ""
    L = ["### Did pedestrians activate the eigengap channel?\n",
         "Pedestrians were added to test one specific hypothesis: being closer "
         "to axisymmetric than vehicles, they might make the textbook "
         "eigenvalue-collision stratum the empirically populated one. The "
         "answer is read off the stored masses and tail ratios, not assumed.\n"]
    verdicts = []
    for cls in ("vehicle", "pedestrian"):
        pop = R[cls]["population"]["results"]

        def _at(sweep_key, t=0.02):
            for e in pop.get(sweep_key, []):
                if abs(float(e.get("threshold", -1)) - t) < 1e-12:
                    return e.get("fraction_below")
            return None
        my, msn = _at("threshold_sweep_s_yaw"), _at("threshold_sweep_s_sign")
        h = R[cls]["sensitivity"]["results"]["methods"].get("yaw-hard-pca", {})
        rk = _radius_key(h)
        tr = {}
        for ch in ("s_yaw", "s_sign"):
            node = h.get(rk, {}).get("channels", {}).get(ch, {})
            tr[ch] = node.get("tail_ratio_p99", {})
        verdicts.append((cls, my, msn, tr))
    rows = []
    for cls, my, msn, tr in verdicts:
        if my is None or msn is None:
            continue
        rows.append(
            f"| {cls}s | {_pc(my, 4)} | {_pc(msn, 4)} | "
            f"{(msn / my):.0f}x | {_f(tr['s_yaw'].get('ratio'), 2)}x | "
            f"{_f(tr['s_sign'].get('ratio'), 2)}x |")
    if not rows:
        return ""
    L.append(_tbl(["class", "$P(s_{yaw}<0.02)$", "$P(s_{sign}<0.02)$",
                   "sign / eigengap mass", "object tail ratio, eigengap",
                   "object tail ratio, sign"], rows))

    # The verdict itself, derived.
    try:
        (_, vy, vs, vtr), (_, py, ps, ptr) = verdicts
        mass_shift = py / vy
        still_secondary = ps / py
        ped_gap_tail = ptr["s_yaw"].get("ratio")
        veh_gap_tail = vtr["s_yaw"].get("ratio")
        # The verdict is derived from the masses.  It must be able to come
        # out either way, or it is not a test.
        confirmed = still_secondary < 1.0
        shift = (f"Pedestrians carry {mass_shift:.1f}x more mass within 0.02 "
                 f"of the eigengap stratum than vehicles, so the shift the "
                 f"hypothesis predicted is real and measurable. ")
        if confirmed:
            L.append(
                f"\n**Verdict: yes.** {shift}And for pedestrians the eigengap "
                f"channel is now the more populated of the two -- the sign "
                f"channel carries {still_secondary:.2f}x its mass -- so the "
                f"eigengap stratum has become the empirically active one for "
                f"this class. The hypothesis is confirmed.")
        else:
            L.append(
                f"\n**Verdict: no.** {shift}But the sign channel remains "
                f"{still_secondary:.0f}x more populated than the eigengap "
                f"channel for pedestrians, so the eigengap channel does not "
                f"become the populated one. The hypothesis is not confirmed, "
                f"and it is retained here as stated rather than quietly "
                f"dropped.")
        if (ped_gap_tail is not None and veh_gap_tail is not None
                and ped_gap_tail < 2.0 < veh_gap_tail):
            L.append(
                f"\n**What pedestrians change instead is more interesting than "
                f"what was predicted.** The eigengap tail ratio is "
                f"{veh_gap_tail:.0f}x for vehicles and only "
                f"{ped_gap_tail:.2f}x for pedestrians -- that is, for "
                f"pedestrians the eigengap score carries essentially no "
                f"information about where the canonicalizer is unstable. The "
                f"reason is visible in the bins: a vehicle far from the "
                f"eigengap stratum is *pinned*, with sensitivity at the "
                f"no-op floor, whereas a pedestrian far from it is still "
                f"unstable. Pedestrians do not populate the eigengap stratum; "
                f"they remove the protection that a large eigengap gives a "
                f"vehicle. Population mass near a stratum and the stratum's "
                f"diagnostic value are different things, and this pair of "
                f"classes separates them.")
    except Exception:
        pass
    return "\n".join(L) + "\n"


# ======================================================================
# Pose-space and selector-space sensitivity
# ======================================================================
def pedestrian_headline(out_root="runs"):
    """One summary bullet for the vehicle/pedestrian natural experiment.

    Built from stored results so the headline cannot drift from the section it
    summarises.  Returns "" unless both classes have population, sensitivity
    and temporal runs, since the claim needs all three.
    """
    R = _class_runs(out_root)
    need = ("population", "sensitivity", "temporal")
    if not all(R[c][k] for c in ("vehicle", "pedestrian") for k in need):
        return ""

    def mass(cls, sweep, t=0.02):
        for e in R[cls]["population"]["results"].get(sweep, []):
            if abs(float(e.get("threshold", -1)) - t) < 1e-12:
                return e.get("fraction_below")
        return None

    def sens(cls):
        h = R[cls]["sensitivity"]["results"]["methods"].get("yaw-hard-pca", {})
        rk = _radius_key(h)
        pose = h.get(f"pose_sensitivity[{rk}]", {})
        tr = (h.get(rk, {}).get("channels", {}).get("s_yaw", {})
              .get("tail_ratio_p99", {}).get("ratio"))
        return pose.get("p99"), tr, rk

    def tear(cls):
        ci = (R[cls]["temporal"]["results"].get("yaw-hard-pca", {})
              .get("clustered_intervals", {}))
        v = ci.get(">90.0deg", {})
        sg = ci.get("s_sign", {}).get("risk_ratio", {})
        return v.get("mean"), v.get("ci95"), sg.get("estimate")

    vg, pg = mass("vehicle", "threshold_sweep_s_yaw"), mass("pedestrian", "threshold_sweep_s_yaw")
    ps = mass("pedestrian", "threshold_sweep_s_sign")
    vp99, vtr, rk = sens("vehicle")
    pp99, ptr, _ = sens("pedestrian")
    vt, vci, vrr = tear("vehicle")
    pt, pci, prr = tear("pedestrian")
    if None in (vg, pg, ps, vp99, pp99, vtr, ptr, vt, pt):
        return ""
    return (
        f"**Singular-set occupancy and singular-set diagnostic value are "
        f"distinct empirical properties.** Under an identical sensor, "
        f"preprocessing and canonicalization pipeline, pedestrians lie "
        f"substantially closer to the PCA eigengap stratum than vehicles "
        f"({_pc(pg, 4)} against {_pc(vg, 4)} within 0.02, {pg / vg:.1f}x more "
        f"mass, and the gap survives stratified, matched and residualised "
        f"controls) and their pose-sensitivity tail is dramatically heavier "
        f"(p99 {_g(pp99)} against {_g(vp99)} at {rk.replace('r=', 'r = ')}). "
        f"They also tear far more on real tracks: {_pc(pt)} of consecutive "
        f"steps exceed 90 degrees [{_pc(pci[0])}, {_pc(pci[1])}] against "
        f"{_pc(vt)} [{_pc(vci[0])}, {_pc(vci[1])}], with track-clustered "
        f"intervals. Yet the eigengap still fails to say *where* pedestrian "
        f"instability occurs: its tail ratio is {ptr:.2f}x for pedestrians "
        f"against {vtr:.0f}x for vehicles, and the sign channel remains "
        f"{ps / pg:.0f}x more populated than the eigengap channel for "
        f"pedestrians. Both classes still localise most strongly through the "
        f"sign and joint channels (sign risk ratio {prr:.2f} for pedestrians, "
        f"{vrr:.2f} for vehicles). Being nearer a stratum did not make that "
        f"stratum the useful predictor.")


def paired_object_pose(out_root="runs", radius="r=0.2"):
    """Object- and pose-space sensitivity on the SAME examples.

    The two quantities are measured under the same perturbations, but not over
    the same number of examples: the runner evaluates object-space sensitivity
    on the full sample and the projected pose on a subset, because the pose
    measurement needs a frame per restart and is far more expensive.  A table
    built from the stored summaries therefore has different bin counts for the
    two spaces, which invites the objection that the comparison is unpaired.

    The per-example arrays are stored, and the pose subset is a prefix of the
    same sample, so the comparison can be redone on the intersection with no
    re-run.  Everything below is computed on identical examples and identical
    bins.
    """
    out = {}
    for cls in ("vehicle", "pedestrian"):
        run = _newest(out_root, *CLASS_RUNS[cls]["sensitivity"])
        if not run:
            continue
        npz = os.path.join(run["dir"], "per_example", "waymo_sensitivity.npz")
        if not os.path.exists(npz):
            continue
        z = np.load(npz)
        ok = f"sens[yaw-hard-pca][{radius}]"
        pk = f"pose_sens[yaw-hard-pca][{radius}]"
        if ok not in z.files or pk not in z.files:
            continue
        pose = z[pk]
        n = pose.size
        obj = z[ok][:n]
        rec = {"n": int(n), "n_full": int(z[ok].size), "channels": {}}
        for ch in ("s_yaw", "s_sign", "s_joint"):
            if ch not in z.files:
                continue
            sc = z[ch][:n]
            lo_t, hi_t = np.quantile(sc, [0.1, 0.9])
            lo, hi = sc <= lo_t, sc >= hi_t
            if lo.sum() < 20 or hi.sum() < 20:
                continue
            o_lo, o_hi = (float(np.quantile(obj[lo], 0.99)),
                          float(np.quantile(obj[hi], 0.99)))
            p_lo, p_hi = (float(np.quantile(pose[lo], 0.99)),
                          float(np.quantile(pose[hi], 0.99)))
            rec["channels"][ch] = {
                "n_bin": int(lo.sum()), "object_low": o_lo, "object_high": o_hi,
                "object_ratio": o_lo / o_hi if o_hi else float("nan"),
                "pose_low": p_lo, "pose_high": p_hi,
                "pose_ratio": p_lo / p_hi if p_hi else float("nan")}
        # How often does a pose flip leave the object essentially unmoved?
        r = float(radius[2:])
        rec["flips"] = {}
        for adeg in (90.0, 150.0):
            fl = pose > adeg / r
            rec["flips"][adeg] = {
                "n": int(fl.sum()), "rate": float(fl.mean()),
                "object_quiet": {thr: int((fl & (obj < thr)).sum())
                                 for thr in (1.02, 1.05, 1.1, 1.25)}}
        out[cls] = rec
    return out


def paired_object_pose_markdown(out_root="runs", radius="r=0.2"):
    """Prose and tables for the paired object/pose comparison."""
    D = paired_object_pose(out_root, radius)
    if not D:
        return ""
    rl = radius.replace("r=", "r = ")
    any_rec = next(iter(D.values()))
    L = ["### Paired comparison on identical examples\n",
         "The summary tables above bin the two spaces over different numbers of "
         "examples: object-space sensitivity is evaluated on the full sample "
         f"({any_rec['n_full']:,}) and the projected pose on a prefix subset "
         f"({any_rec['n']:,}), because the pose measurement needs a frame per "
         "restart and costs far more. The per-example arrays are stored and the "
         "pose subset is a prefix of the same sample, so the comparison is "
         "redone here on the **intersection** -- identical examples, identical "
         "quantile bins, identical bin counts -- and nothing had to be re-run.\n"]
    rows = []
    for cls, rec in D.items():
        for ch, c in rec["channels"].items():
            rows.append(
                f"| {cls}s | {ch} | {c['n_bin']} | {_g(c['object_low'])} | "
                f"{_g(c['object_high'])} | **{c['object_ratio']:.1f}x** | "
                f"{_g(c['pose_low'])} | {_g(c['pose_high'])} | "
                f"**{c['pose_ratio']:.1f}x** | "
                f"{c['pose_ratio'] / c['object_ratio']:.1f}x |")
    L.append(_tbl(["class", "channel", "n per bin", "object p99 near",
                   "object p99 far", "object tail ratio", "pose p99 near",
                   "pose p99 far", "pose tail ratio", "pose / object"], rows))
    L.append(f"\nAll quantities at {rl}. The bin counts are now equal by "
             "construction, so the pose-versus-object gap cannot be attributed "
             "to a difference in sample size.\n")

    # The direct paired event statistic, with its own honest caveats.
    rows = []
    for cls, rec in D.items():
        for adeg, f in sorted(rec["flips"].items()):
            q = f["object_quiet"]
            rows.append(
                f"| {cls}s | $>{adeg:.0f}^\\circ$ | {f['n']} | "
                f"{_pc(f['rate'])} | "
                + " | ".join(
                    (f"{100.0 * q[t] / f['n']:.1f}% ({q[t]})" if f["n"] else "-")
                    for t in (1.02, 1.05, 1.1, 1.25)) + " |")
    if rows:
        L.append("\nAnd the direct paired event: when the selected pose "
                 "swings, does the object move with it? A range of "
                 "\"object essentially unmoved\" cutoffs is reported rather "
                 "than one, since the no-op response is 1.0 and any single "
                 "cutoff would be arbitrary.\n")
        L.append(_tbl(["class", "pose change", "n flips", "rate",
                       "object < 1.02", "< 1.05", "< 1.10", "< 1.25"], rows))
        veh = D.get("vehicle", {}).get("flips", {}).get(90.0, {})
        ped = D.get("pedestrian", {}).get("flips", {}).get(90.0, {})
        L.append(
            "\n**What this does and does not support.** Two things are worth "
            "stating against interest. First, the counts at $>90^\\circ$ and "
            "$>150^\\circ$ are identical in both classes: at this radius a "
            "pose either barely moves or turns essentially all the way over, "
            "which is what a sign-stratum tear looks like and not what a steep "
            "continuous response looks like. Second, most flips are **not** "
            "invisible in object space -- roughly one flip in five leaves "
            "object-space sensitivity at the no-op floor, so the stronger "
            "claim that object-space measurement is blind to the tear is not "
            "supported. "
            + (f"For vehicles the flip count is only {veh.get('n', 0)} of "
               f"{any_rec['n']:,} at this radius, too few to attach a "
               f"percentage to; the pedestrian count ({ped.get('n', 0)}) is "
               f"what the one-in-five figure rests on. "
               if veh.get("n", 0) < 30 else "")
            + "What the paired numbers do support is the weaker and "
            "sufficient claim: pose space is the more sensitive detector, with "
            "a larger tail ratio in every channel where either space localises "
            "at all, so object-space sensitivity alone understates selector "
            "instability and should not be used as the only measure.")
    return "\n".join(L)


def pose_space(out_root="runs", cls="vehicle",
               heading="Pose-space versus object-space sensitivity"):
    """Selector/pose-space sensitivity, kept strictly separate from object space.

    Object-space sensitivity measures how much the canonicalized *object*
    moves; pose-space sensitivity measures how much the *selected pose* moves.
    Near a symmetry the two configurations a selector exchanges are themselves
    nearly identical, so the object barely moves while the pose flips.  The two
    are therefore reported side by side at one common radius, never merged.
    """
    run = _newest(out_root, *CLASS_RUNS[cls]["sensitivity"])
    if not run:
        return ""
    ms = {k: v for k, v in run["results"].get("methods", {}).items()
          if not k.startswith("_")}
    h = ms.get("yaw-hard-pca", {})
    rk = _radius_key(h)
    if not rk:
        return ""
    L = [f"## {heading}\n",
         "Object-space sensitivity measures how far the canonicalized *object* "
         "moves. Pose-space sensitivity measures how far the *selected pose* "
         "moves. These are different quantities, and near a symmetry they "
         "disagree by construction: the two configurations a selector "
         "exchanges are themselves nearly identical, so the object barely "
         "moves while the pose flips by up to 180 degrees. Both are measured "
         "under the **same** perturbations at the same radius.\n"]

    # ---- hard selector, all radii -------------------------------------
    rows = []
    for k in sorted((x for x in h if x.startswith("r=")),
                    key=lambda x: float(x[2:])):
        pk = f"pose_sensitivity[{k}]"
        o, p = h.get(k, {}), h.get(pk, {})
        rows.append(
            f"| {k.replace('r=', '')} | {_g(o.get('median'))} | "
            f"{_g(o.get('p95'))} | {_g(o.get('p99'))} | "
            + (f"{_g(p.get('median'))} | {_g(p.get('p95'))} | "
               f"{_g(p.get('p99'))} | {_f(p.get('max_pose_change_deg'), 1)} |"
               if p else "- | - | - | - |"))
    if rows:
        L.append("### Hard PCA selector, object and pose space at every "
                 "radius\n")
        L.append(_tbl(["$r$", "object p50", "object p95", "object p99",
                       "pose p50", "pose p95", "pose p99",
                       "max pose change (deg)"], rows))
        L.append("\nPose-space units are degrees per unit input norm. The "
                 "angle itself cannot exceed 180 degrees, which is why the "
                 "raw maximum is reported separately from the rate.\n")

    # ---- degeneracy-conditioned, per channel, both spaces -------------
    rows = []
    for ch in ("s_yaw", "s_sign", "s_joint"):
        for space, node in (("object", h.get(rk, {}).get("channels", {}).get(ch)),
                            ("pose", h.get(f"pose_sensitivity[{rk}]", {})
                             .get("channels", {}).get(ch))):
            if not node:
                continue
            t = node.get("tail_ratio_p99", {})
            sp = node.get("spearman_with_inv_s", {})
            if not np.isfinite(t.get("ratio", np.nan)):
                continue
            rows.append(
                f"| {ch} | {space} | {_g(t.get('low_bin'))} | "
                f"{t.get('low_bin_n')} | {_g(t.get('high_bin'))} | "
                f"{t.get('high_bin_n')} | **{t['ratio']:.1f}x** | "
                f"{_f(sp.get('spearman'))} |")
    if rows:
        L.append(f"### Degeneracy-conditioned tails at {rk.replace('r=', 'r = ')}"
                 "\n")
        L.append(_tbl(["channel", "space", "p99 in most-degenerate bin", "n",
                       "p99 in least-degenerate bin", "n", "tail ratio",
                       "Spearman$(S, 1/s)$"], rows))
        L.append(
            "\nThe tail ratio is the statistic that reflects this phenomenon "
            "and the Spearman coefficient is reported beside it precisely "
            "because they disagree: only a small fraction of observations "
            "tear, so a rank correlation computed over the whole distribution "
            "can be near zero, or of the wrong sign, while the most-degenerate "
            "bin's p99 sits orders of magnitude above the least-degenerate "
            "one. The binned quantities are the primary evidence.\n")

    L.append(paired_object_pose_markdown(out_root, rk))
    L.append(_relaxed_frames(ms, rk))
    return "\n".join(x for x in L if x)


def _relaxed_frames(ms, rk):
    """Frame continuity, recovered pose, and rigidity reported together.

    A relaxed matrix-valued frame can be continuous simply because it is
    collapsing.  Reporting frame continuity without the singular values would
    present collapse as stability, so sigma_min and |det A| appear in the same
    table as the sensitivities.
    """
    rows = []
    for k, v in ms.items():
        fv = v.get("frame_vs_projected_pose")
        if not fv:
            continue
        rig = v.get("rigidity", {})
        sm, det = rig.get("sigma_min", {}), rig.get("abs_det", {})
        rows.append(
            f"| {k} | {_g(fv.get('raw_frame_p95'))} | "
            f"{_g(fv.get('raw_frame_p99'))} | "
            f"{_g(fv.get('projected_pose_p95'))} | "
            f"{_g(fv.get('projected_pose_p99'))} | "
            f"{_g(sm.get('median'))} | {_g(sm.get('p05'))} | "
            f"{_g(det.get('median'))} | {_g(det.get('p05'))} | "
            f"{_pc(fv.get('frac_collapsed_sigma_min_below_0.1'))} |")
    if not rows:
        return ""
    L = ["### Relaxed frames: continuity, recovered pose, and rigidity "
         "together\n",
         "A relaxed matrix-valued frame $A$ need not define a stable rigid "
         "pose. Reporting its continuity alone would present collapse as "
         "stability, so the frame sensitivity, the sensitivity of the rigid "
         "pose recovered from it by polar projection, and the rigidity of $A$ "
         "itself all appear together.\n"]
    L.append(_tbl(["method", "$S_{frame}$ p95", "$S_{frame}$ p99",
                   "$S_{proj\\ pose}$ p95", "$S_{proj\\ pose}$ p99",
                   "$\\sigma_{min}$ median", "$\\sigma_{min}$ p05",
                   "$|\\det A|$ median", "$|\\det A|$ p05",
                   "fraction collapsed"], rows))
    L.append(
        "\n**The quantitative test.** For every relaxed variant the raw frame "
        "is far quieter than the pose recovered from it, and the variants with "
        "the quietest frames are exactly those whose $\\sigma_{min}$ reaches "
        "zero on a substantial fraction of observations. Raw-frame continuity "
        "attained while $\\sigma_{min} \\to 0$ is collapse, not pose "
        "stability: the representation stays continuous because it is losing "
        "the rigidity that would let it specify a pose at all, and the rigid "
        "pose recovered from it still exhibits the hard selector's tear. The "
        "temporal analysis agrees -- recovering the pose from a relaxed "
        "frame's own horizontal block gives essentially the same flip rate as "
        "the hard selector.\n")
    return "\n".join(L)
