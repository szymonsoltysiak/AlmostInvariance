"""Validate generated reports against stored raw results (plan §2).

The reports in this repository are *generated* from run JSONs, so numeric
traceability is structural rather than something to be spot-checked.  What can
still go wrong is subtler, and this module checks for exactly those failures:

* a report on disk is **stale** -- produced from older runs, or hand-edited, so
  its numbers no longer match what the stored results say;
* a report cites a run whose manifest says the working tree was **dirty**, so
  the number cannot be reproduced from a named commit;
* a table and its surrounding prose use **different sensitivity radii** or
  different near/far thresholds;
* a **method name** appears in prose that does not exist in the source results;
* a report **claims multiple seeds** while only some are present;
* prose makes a **qualitative claim that its own table contradicts** (for
  example calling a p99 "heavy" when the displayed p99 is close to 1).

Exit status is non-zero if any check fails, so this can gate a release.
"""
from __future__ import annotations

import difflib
import glob
import json
import os
import re
import tempfile

import numpy as np

from .paper_artifacts import SOURCES, latest_runs

# generated documents and the builder that produces each
GENERATED = {
    "reports/iclr_realdata_results.md": ("final_report", "path"),
    "RESULTS_ICLR.md": ("results_digest", "path"),
}

# Documents that are generated but whose builder takes a directory, so the
# byte-identity check does not apply; they are still scanned for forbidden
# claims and stale method names.
SCANNED = [
    "reports/iclr_final_experiments.md",
    "reports/iclr_reviewers_checks.md",
    "reports/active_strata.md",
    "reports/iclr_final_tables.md",
]

# Claims the plan (§30) forbids, because the evidence supports only narrower
# versions of each.  Checked verbatim against every generated document.
FORBIDDEN_CLAIMS = [
    "all canonicalizers are unstable",
    "relaxation always harms",
    "canonicalization causes poor force",
    "same singular stratum matters in every domain",
    "object-space sensitivity captures canonicalization stability",
]
# "theoretical lower bound" is forbidden as an ASSERTION but must be allowed
# where a document explicitly disclaims it.
DISCLAIMED = ["not a theoretical lower bound",
              "never a theoretical lower bound",
              "Do not call any empirical frontier a theoretical lower bound"]


class Finding:
    def __init__(self, level, check, message):
        self.level, self.check, self.message = level, check, message

    def __repr__(self):
        return f"[{self.level}] {self.check}: {self.message}"


def _load(p):
    with open(p) as f:
        return json.load(f)


def _man(d):
    p = os.path.join(d, "manifest.json")
    return _load(p) if os.path.exists(p) else {}


# --------------------------------------------------------------------------

def check_reports_current(out_root="runs") -> list:
    """A generated report must equal what regenerating it now produces.

    This is the strongest traceability check available: if the file on disk
    differs from a fresh render of the stored results, then either the report is
    stale or it was edited by hand, and in both cases its numbers no longer
    provably trace to the raw outputs.
    """
    from . import final_report, results_digest
    builders = {"final_report": final_report.build,
                "results_digest": results_digest.build}
    out = []
    for path, (builder, kw) in GENERATED.items():
        if not os.path.exists(path):
            out.append(Finding("WARN", "report-present",
                               f"{path} has not been generated"))
            continue
        with tempfile.TemporaryDirectory() as td:
            tmp = os.path.join(td, os.path.basename(path))
            try:
                builders[builder](out_root=out_root, **{kw: tmp})
            except Exception as e:
                out.append(Finding("FAIL", "report-regenerable",
                                   f"{path}: regeneration failed: {e!r}"))
                continue
            a = open(path).read().splitlines()
            b = open(tmp).read().splitlines()
        if a == b:
            out.append(Finding("OK", "report-current",
                               f"{path} matches a fresh render"))
        else:
            diff = list(difflib.unified_diff(a, b, lineterm="", n=0))
            changed = [l for l in diff if l.startswith(("+", "-"))
                       and not l.startswith(("+++", "---"))]
            out.append(Finding(
                "FAIL", "report-current",
                f"{path} does NOT match a fresh render "
                f"({len(changed)} differing lines) -- it is stale or was edited "
                f"by hand, so its numbers no longer provably trace to stored "
                f"results. First difference: {changed[0][:160] if changed else '?'}"))
    return out


def check_runs_clean(out_root="runs", require_final=False) -> list:
    """Source runs must come from a clean tree if they feed paper artifacts."""
    out = []
    runs = latest_runs(out_root)
    for name, info in runs.items():
        m = _man(info["dir"])
        if not m:
            out.append(Finding("FAIL", "manifest-present",
                               f"{name}: {info['dir']} has no manifest.json, so "
                               f"its provenance is unrecoverable"))
            continue
        git = m.get("git", {})
        if git.get("dirty"):
            lvl = "FAIL" if require_final else "WARN"
            out.append(Finding(lvl, "run-clean",
                               f"{name}: run at {info['dir']} was produced from "
                               f"a DIRTY tree (commit "
                               f"{str(git.get('commit'))[:8]}); it cannot be "
                               f"reproduced and must not be a paper artifact"))
        if require_final and not m.get("final"):
            out.append(Finding("FAIL", "run-final",
                               f"{name}: run at {info['dir']} is not marked "
                               f"final (run with --final)"))
        for field in ("seed", "config", "env", "start_time"):
            if m.get(field) in (None, {}):
                out.append(Finding("WARN", "manifest-complete",
                                   f"{name}: manifest lacks '{field}'"))
    return out


_RADIUS_RE = re.compile(r"r\s*=\s*([0-9.eE+-]+)")


def check_radius_consistency(out_root="runs") -> list:
    """Prose and tables in one report must not mix sensitivity radii.

    A real instance of this bug shipped once: a table rendered the smallest
    radius while the surrounding prose quoted the largest, producing an
    internally contradictory document.
    """
    out = []
    for path in GENERATED:
        if not os.path.exists(path):
            continue
        text = open(path).read()
        for m in re.finditer(r"^#+ .*$", text, flags=re.M):
            start = m.end()
            nxt = re.search(r"^#+ ", text[start:], flags=re.M)
            body = text[start:start + (nxt.start() if nxt else len(text))]
            radii = set(_RADIUS_RE.findall(body))
            radii = {r for r in radii if _finite(r)}
            if len(radii) > 1:
                out.append(Finding(
                    "WARN", "radius-consistency",
                    f"{path}, section '{m.group(0).strip()[:60]}' mentions "
                    f"multiple radii {sorted(radii)} -- confirm the table and "
                    f"prose refer to the same one"))
    if not out:
        out.append(Finding("OK", "radius-consistency",
                           "no section mixes sensitivity radii"))
    return out


def _finite(x):
    try:
        v = float(x)
        return np.isfinite(v)
    except ValueError:
        return False


def check_methods_exist(out_root="runs") -> list:
    """Every method named in a report must exist in its source results."""
    out = []
    runs = latest_runs(out_root)
    known = set()
    for name, info in runs.items():
        r = _load(info["results"])
        ms = r.get("methods", r)
        if isinstance(ms, dict):
            known |= {k for k in ms if not k.startswith("_")}
        known |= {k for k in r if not k.startswith("_")}
    if not known:
        return [Finding("WARN", "methods-exist", "no runs to check against")]
    for path in GENERATED:
        if not os.path.exists(path):
            continue
        text = open(path).read()
        # backticked identifiers that look like method names
        cited = set(re.findall(r"`([a-z0-9][a-z0-9\-=.()+_]{3,40})`", text))
        suspicious = {c for c in cited
                      if re.search(r"(canon|sort|pca|frame|relax|avg|average|"
                                   r"boltzmann|equivariant|invariant|deepsets|"
                                   r"augment|transformer)", c)}
        # A prose mention may name a method FAMILY rather than an exact
        # configuration ("group-average" for "group-average(K=36)"), which is
        # legitimate; only flag citations that match nothing at all.
        def matches(c):
            return any(c == k or k.startswith(c) or c.startswith(k)
                       for k in known)
        missing = {c for c in suspicious if not matches(c)}
        for c in sorted(missing):
            out.append(Finding("WARN", "methods-exist",
                               f"{path} cites `{c}` which is not a method in "
                               f"any stored result"))
    if not out:
        out.append(Finding("OK", "methods-exist",
                           "all cited method names appear in stored results"))
    return out


def check_seed_claims(out_root="runs") -> list:
    """A claim of multiple seeds must be backed by runs at each seed."""
    out = []
    by_name = {}
    for name, (pat, fname) in SOURCES.items():
        seeds = set()
        for d in glob.glob(os.path.join(out_root, pat)):
            if not os.path.exists(os.path.join(d, fname)):
                continue
            m = _man(d)
            if m.get("seed") is not None:
                seeds.add(int(m["seed"]))
        by_name[name] = seeds
    for path in GENERATED:
        if not os.path.exists(path):
            continue
        text = open(path).read()
        claims = re.findall(r"seeds?\s+0\s*,\s*1\s*,\s*2", text)
        if claims:
            for name, seeds in by_name.items():
                if seeds and not {0, 1, 2} <= seeds:
                    out.append(Finding(
                        "FAIL", "seed-claims",
                        f"{path} claims seeds 0,1,2 but {name} has only seeds "
                        f"{sorted(seeds)} on disk"))
    if not out:
        out.append(Finding("OK", "seed-claims",
                           "no unsupported multi-seed claim found"))
    return out


def check_prose_vs_tables(out_root="runs") -> list:
    """Flag qualitative prose that its own table contradicts.

    Currently checks the specific pattern that caused trouble: describing a tail
    as heavy when the largest p99 in the same section is not actually large.
    """
    out = []
    for path in GENERATED:
        if not os.path.exists(path):
            continue
        text = open(path).read()
        for m in re.finditer(r"^#+ .*$", text, flags=re.M):
            start = m.end()
            nxt = re.search(r"^#+ ", text[start:], flags=re.M)
            body = text[start:start + (nxt.start() if nxt else len(text))]
            if not re.search(r"heavy (p99|tail)|heavy-tailed", body, re.I):
                continue
            # Check the row of the method the prose actually names.  Taking the
            # max over the whole section was too coarse: a section once claimed
            # a heavy tail for finite-frame(K=4) while its own row showed 0.989,
            # and the check passed because a different method's row held 5.7.
            named = set()
            for sent in re.split(r"(?<=[.!?])\s+", body):
                if re.search(r"heavy (p99|tail)|heavy-tailed", sent, re.I):
                    named.update(re.findall(r"`([^`]+)`", sent))
            checked = False
            for meth in sorted(named):
                for line in body.splitlines():
                    st = line.strip()
                    if not st.startswith("|"):
                        continue
                    cells = [c.strip() for c in st.strip("|").split("|")]
                    if not cells or cells[0].strip("` ") != meth:
                        continue
                    nums = [float(c) for c in cells[1:] if _finite(c)]
                    checked = True
                    if nums and max(nums) < 2.0:
                        out.append(Finding(
                            "FAIL", "prose-vs-table",
                            f"{path}, section "
                            f"'{m.group(0).strip()[:50]}' describes a heavy "
                            f"tail for `{meth}` but the largest value in that "
                            f"method's own row is {max(nums):.3g}. Either the "
                            f"row is built at a different radius than the "
                            f"prose discusses, or one of the two is stale."))
            if not checked:
                nums = [float(x) for x in re.findall(
                    r"\|\s*([0-9]+\.?[0-9eE+-]*)\s*(?=\|)", body)
                    if _finite(x)]
                if nums and max(nums) < 2.0:
                    out.append(Finding(
                        "WARN", "prose-vs-table",
                        f"{path}, section '{m.group(0).strip()[:50]}' describes "
                        f"a heavy tail but the largest tabulated value is "
                        f"{max(nums):.3g}"))
    if not out:
        out.append(Finding("OK", "prose-vs-table",
                           "no qualitative claim contradicted by its own table"))
    return out


def check_forbidden_claims() -> list:
    """No generated document may state a claim the plan rules out (§30).

    These are all statements the evidence does not support: the domains
    deliberately disagree, relaxation's cost is task-dependent, and the
    molecular result is about a sensitivity tail rather than about accuracy.
    A generated document asserting one of them would overstate the work, so it
    is a hard failure rather than a warning.
    """
    out = []
    for path in list(GENERATED) + SCANNED:
        if not os.path.exists(path):
            continue
        text = open(path).read()
        low = text.lower()
        for claim in FORBIDDEN_CLAIMS:
            # allow it inside an explicit "must not be made" list
            idx = low.find(claim)
            while idx >= 0:
                window = low[max(0, idx - 400):idx]
                if not any(k in window for k in
                           ("must not", "not supported", "do not write",
                            "forbidden", "not be made", "never")):
                    out.append(Finding("FAIL", "forbidden-claim",
                                       f"{path} asserts \"{claim}\""))
                    break
                idx = low.find(claim, idx + 1)
        # "theoretical lower bound" is forbidden as an ASSERTION but must be
        # allowed where a document explicitly disclaims it or lists it among the
        # claims not to make.  Look for a negation in the preceding window
        # rather than matching fixed phrases, since the wording varies.
        idx = low.find("theoretical lower bound")
        while idx >= 0:
            window = low[max(0, idx - 300):idx]
            if not any(k in window for k in
                       ("not ", "never", "must not", "do not", "rather than",
                        "forbidden", "no ")):
                out.append(Finding(
                    "FAIL", "forbidden-claim",
                    f"{path} mentions a theoretical lower bound without "
                    f"disclaiming it; an empirical frontier must be described "
                    f"as a frontier over evaluated configurations"))
                break
            idx = low.find("theoretical lower bound", idx + 1)
    if not out:
        out.append(Finding("OK", "forbidden-claim",
                           "no generated document asserts a claim §30 rules out"))
    return out


def check_final_runs_used(out_root="runs") -> list:
    """The final documents must be built from runs marked --final."""
    out = []
    if not os.path.exists("reports/iclr_final_experiments.md"):
        return [Finding("WARN", "final-runs-used",
                        "reports/iclr_final_experiments.md not generated")]
    runs = latest_runs(out_root)
    nonfinal = []
    for name, info in runs.items():
        m = _man(info["dir"])
        if not m.get("final"):
            nonfinal.append(f"{name} ({os.path.basename(info['dir'])})")
    if nonfinal:
        out.append(Finding("WARN", "final-runs-used",
                           "these runs are NOT marked final and must not back a "
                           "paper artifact: " + ", ".join(sorted(nonfinal))))
    else:
        out.append(Finding("OK", "final-runs-used",
                           "every source run is marked final"))
    return out


# The conditions §28 gives for the experimental work being complete.  Encoded
# so "are we done?" is a command rather than a judgement call.
STOPPING_CONDITIONS = [
    ("main-paper trained results use seeds 0,1,2",
     [("waymo-retrieval-*", "waymo_retrieval.json", (0, 1, 2)),
      ("spice-energy-force-*", "spice_energy_force.json", (0, 1, 2))]),
    ("all final runs come from a clean commit", "clean"),
    ("Waymo A3 has track-clustered uncertainty",
     [("waymo-temporal-vehicle-*", "waymo_temporal.json", None)]),
    ("pose-space sensitivity is reported",
     [("waymo-sensitivity-vehicle-*", "waymo_sensitivity.json", None)]),
    ("pedestrian vs vehicle population geometry is known",
     [("waymo-class-comparison-*", "waymo_class_comparison.json", None)]),
    ("at least one pedestrian temporal analysis is complete",
     [("waymo-temporal-pedestrian-*", "waymo_temporal.json", None)]),
    ("major tears have undergone refinement testing", "refinement"),
    ("retrieval results are localised by singular channel", "channels"),
    ("molecular sensitivity is linked to canonicalizer sensitivity", "attrib"),
    ("all final tables trace programmatically to raw results", "reports"),
    ("null and negative results remain documented", "nulls"),
]


def check_stopping_conditions(out_root="runs") -> list:
    """Report which §28 completion conditions are met (informational)."""
    out = []

    def seeds_for(pat, fname):
        got = set()
        for d in glob.glob(os.path.join(out_root, pat)):
            if not os.path.exists(os.path.join(d, fname)):
                continue
            m = _man(d)
            if m.get("final") and m.get("seed") is not None:
                got.add(int(m["seed"]))
        return got

    for name, spec in STOPPING_CONDITIONS:
        ok, detail = False, ""
        if isinstance(spec, list):
            oks = []
            for pat, fname, want in spec:
                got = seeds_for(pat, fname)
                oks.append(got >= set(want) if want else bool(got))
                detail += f" {pat.split('-*')[0]}:{sorted(got)}"
            ok = all(oks)
        elif spec == "clean":
            runs = latest_runs(out_root)
            bad = [k for k, v in runs.items() if _man(v["dir"]).get("git", {}).get("dirty")]
            ok, detail = not bad, (f" dirty: {bad}" if bad else "")
        elif spec == "refinement":
            for pat in ("waymo-temporal-vehicle-*", "waymo-temporal-pedestrian-*"):
                for d in sorted(glob.glob(os.path.join(out_root, pat))):
                    p = os.path.join(d, "waymo_temporal.json")
                    if os.path.exists(p):
                        rs = _load(p).get("refinement_summary", {})
                        if rs.get("n_tested", 0) >= 25:
                            ok = True
                            detail = f" n_tested={rs['n_tested']}"
        elif spec == "channels":
            for d in sorted(glob.glob(os.path.join(out_root, "waymo-retrieval-*"))):
                p = os.path.join(d, "waymo_retrieval.json")
                if os.path.exists(p):
                    ms = _load(p).get("methods", {})
                    if any("channel_decomposition" in v for v in ms.values()
                           if isinstance(v, dict)):
                        ok = True
        elif spec == "attrib":
            for d in sorted(glob.glob(os.path.join(out_root,
                                                   "spice-energy-force-*"))):
                p = os.path.join(d, "spice_energy_force.json")
                if os.path.exists(p):
                    ms = _load(p).get("methods", {})
                    if any("canon_sensitivity_vs_force_sensitivity" in v
                           for v in ms.values() if isinstance(v, dict)):
                        ok = True
        elif spec == "reports":
            ok = all(os.path.exists(p) for p in list(GENERATED) + SCANNED)
        elif spec == "nulls":
            p = "reports/iclr_final_experiments.md"
            ok = os.path.exists(p) and "Null and negative results" in open(p).read()
        out.append(Finding("OK" if ok else "WARN", "stopping-condition",
                           f"[{'x' if ok else ' '}] {name}{detail}"))
    return out


def check_incomplete_runs(out_root="runs") -> list:
    """Report run directories with a manifest but no results file.

    A run that was killed keeps the ``end_time`` of its early provenance write,
    which makes it look on paper like a run that finished in two seconds.  The
    results file is what actually distinguishes the two, so list the ones that
    lack it.  Reporting is enough: these directories are already invisible to
    every generator, which requires the results file before it will read a run.
    """
    out = []
    for d in sorted(glob.glob(os.path.join(out_root, "*"))):
        mp = os.path.join(d, "manifest.json")
        if not os.path.exists(mp):
            continue
        m = _man(d)
        name = m.get("name") or os.path.basename(d)
        results = [x for x in os.listdir(d)
                   if x.endswith(".json") and x != "manifest.json"]
        if results:
            continue
        out.append(Finding(
            "WARN", "incomplete-run",
            f"{os.path.basename(d)} has a manifest but no results file: "
            f"interrupted or still running ({name}, "
            f"final={bool(m.get('final'))}). Generators skip it."))
    return out


# Signatures of a formatter that failed to find its value, in prose rather
# than in a table cell.  A "-" inside a table means "not applicable"; a "-"
# where a number was interpolated into a sentence means the report is asserting
# something it could not measure.  A confounder section once shipped reading
# "median ratio -x" directly above the conclusion that the effect was not a
# sparsity artefact, which is why this check exists.
PLACEHOLDER_PATTERNS = [
    (r"(?<![\w)])-x\b", "a dash where a ratio should be (\"-x\")"),
    (r"- versus -", "a dash on both sides of a comparison"),
    (r"=\s*-\s*[,.]", "a dash as the value of an equality"),
    (r"\bof\s+-\s*[x,.]", "a dash as the value of \"of\""),
    (r"\(-\s*,\s*-\)|\[-\s*,\s*-\]", "a dash-only interval"),
    (r"\bnan\b|\bNaN\b|\bNone\b", "an unformatted nan/None"),
]


def check_placeholder_values(paths=None) -> list:
    """Fail on formatter placeholders left in report prose."""
    import re

    out = []
    for path in (paths if paths is not None else list(GENERATED) + SCANNED):
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            lines = fh.readlines()
        hits = []
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            # Table rows legitimately carry "-" for not-applicable cells.
            if stripped.startswith("|") or stripped.startswith("```"):
                continue
            for pat, why in PLACEHOLDER_PATTERNS:
                if re.search(pat, line):
                    hits.append(f"line {i}: {why} -- {stripped[:90]}")
        if hits:
            out.append(Finding(
                "FAIL", "placeholder-value",
                f"{path} has {len(hits)} unfilled value(s) in prose, so it "
                f"states results it could not read from the stored runs. "
                f"First: {hits[0]}"))
        else:
            out.append(Finding("OK", "placeholder-value",
                               f"{path}: no unfilled values in prose"))
    return out


# ----------------------------------------------------------------------
# Hand-typed claims in generator prose, each resolvable from stored results.
#
# Machine-generated tables are traceable by construction and the byte-identity
# check already proves the reports were rendered from current runs.  What that
# cannot catch is a number somebody typed into a prose string, which was true
# when it was typed and has since gone stale.  That has happened repeatedly
# here, so each such number is registered with a resolver and compared.
#
# An earlier version of this check compared report numbers against a bag of
# every float in every stored JSON.  It reported 100% coverage and passed
# deliberately fabricated values, because with that many stored numbers almost
# any value finds a match.  A check that cannot fail is worse than no check.
# ----------------------------------------------------------------------
def _paired_retrieval(metric="recall1"):
    from . import seed_aggregate as SA
    out = SA.paired_within_seed("waymo_retrieval", "no-canon", metric=metric)
    return out.get("per_seed", {})


def _retrieval_agg():
    from . import final_tables as FT
    return FT.retrieval_near_far()


def _collapse_fraction(arm, cls="vehicle"):
    from . import sections as SEC
    run = SEC._newest("runs", *SEC.CLASS_RUNS[cls]["sensitivity"])
    if not run:
        return None
    v = run["results"].get("methods", {}).get(arm, {})
    return v.get("frame_vs_projected_pose", {}).get(
        "frac_collapsed_sigma_min_below_0.1")


def _spice_force_diff(arm, seed):
    from . import seed_aggregate as SA
    d = SA.paired_within_seed("spice_energy_force", "raw",
                              metric="force.mae").get("per_seed", {})
    return d.get(arm, {}).get(str(seed))


CLAIMS = [
    ("collapse fraction, relaxed-sign(t=0.05)", 0.0840,
     lambda: _collapse_fraction("yaw-relaxed-sign(t=0.05)"), 4),
    ("collapse fraction, relaxed-sign(t=0.2)", 0.3008,
     lambda: _collapse_fraction("yaw-relaxed-sign(t=0.2)"), 4),
    ("retrieval paired diff, hard-pca", -0.0152,
     lambda: _paired_retrieval().get("hard-pca", {}).get("_mean"), 4),
    ("retrieval paired diff SD, hard-pca", 0.0053,
     lambda: _paired_retrieval().get("hard-pca", {}).get("_std"), 4),
    ("retrieval paired diff, relaxed-sign(t=0.3)", -0.1998,
     lambda: _paired_retrieval().get("relaxed-sign(t=0.3)", {}).get("_mean"),
     4),
    ("retrieval paired diff SD, relaxed-sign(t=0.3)", 0.0040,
     lambda: _paired_retrieval().get("relaxed-sign(t=0.3)", {}).get("_std"), 4),
    ("retrieval near, relaxed-sign(t=0.3), 3-seed mean", 0.0968,
     lambda: _retrieval_agg().get("methods", {})
     .get("relaxed-sign(t=0.3)", {}).get("near", {}).get("mean"), 4),
    ("retrieval far, relaxed-sign(t=0.3), 3-seed mean", 0.3499,
     lambda: _retrieval_agg().get("methods", {})
     .get("relaxed-sign(t=0.3)", {}).get("far", {}).get("mean"), 4),
    ("spice force diff, hard-pca, seed 0", 0.61,
     lambda: _spice_force_diff("hard-pca", 0), 2),
    ("spice force diff, hard-pca, seed 1", -0.19,
     lambda: _spice_force_diff("hard-pca", 1), 2),
]


def check_manuscript_numbers(out_root="runs", claims=None) -> list:
    """Verify each hand-typed prose number against the stored result.

    Every claim carries the literal as written and a resolver that reads the
    value from stored runs.  A mismatch beyond the printed precision is a
    FAIL, because it means a report asserts a number the runs do not support.
    """
    out = []
    for name, written, resolve, dec in (claims if claims is not None
                                        else CLAIMS):
        try:
            got = resolve()
        except Exception as exc:                      # noqa: BLE001
            out.append(Finding("WARN", "manuscript-numbers",
                               f"{name}: could not resolve ({exc})"))
            continue
        if got is None or not np.isfinite(got):
            out.append(Finding("WARN", "manuscript-numbers",
                               f"{name}: stored value unavailable"))
            continue
        tol = 0.5 * 10.0 ** (-dec)
        if abs(got - written) <= tol:
            out.append(Finding("OK", "manuscript-numbers",
                               f"{name}: prose {written:g} matches stored "
                               f"{got:.{dec + 2}g}"))
        else:
            out.append(Finding(
                "FAIL", "manuscript-numbers",
                f"{name}: prose says {written:g} but the stored value is "
                f"{got:.{dec + 2}g} (tolerance {tol:g}). The prose is stale or "
                f"quotes a different aggregation than it claims."))
    if not out:
        out.append(Finding("OK", "manuscript-numbers", "no claims registered"))
    return out


def check_artifact_provenance(report_dir="reports/artifacts") -> list:
    """Artifacts must record which run each came from."""
    p = os.path.join(report_dir, "artifact_manifest.json")
    if not os.path.exists(p):
        return [Finding("WARN", "artifact-provenance",
                        f"{p} missing; run 'python -m stabench.run artifacts'")]
    man = _load(p)
    out = []
    for name, prov in man.get("sources", {}).items():
        if not prov.get("git_commit"):
            out.append(Finding("WARN", "artifact-provenance",
                               f"artifact source {name} has no git commit"))
        if prov.get("git_dirty"):
            out.append(Finding("WARN", "artifact-provenance",
                               f"artifact source {name} came from a dirty tree"))
    if not out:
        out.append(Finding("OK", "artifact-provenance",
                           f"{len(man.get('sources', {}))} artifact sources have "
                           f"clean provenance"))
    return out


# --------------------------------------------------------------------------

def build(out_root="runs", require_final=False, strict=False,
          stopping=False) -> dict:
    checks = (check_reports_current(out_root)
              + check_runs_clean(out_root, require_final)
              + check_radius_consistency(out_root)
              + check_methods_exist(out_root)
              + check_seed_claims(out_root)
              + check_prose_vs_tables(out_root)
              + check_forbidden_claims()
              + check_final_runs_used(out_root)
              + check_incomplete_runs(out_root)
              + check_placeholder_values()
              + check_manuscript_numbers(out_root)
              + check_artifact_provenance()
              + (check_stopping_conditions(out_root) if stopping else []))
    fails = [c for c in checks if c.level == "FAIL"]
    warns = [c for c in checks if c.level == "WARN"]
    oks = [c for c in checks if c.level == "OK"]
    print(f"[validate-results] {len(oks)} passed, {len(warns)} warnings, "
          f"{len(fails)} failures")
    for c in checks:
        if c.level != "OK":
            print(f"  {c}")
    for c in oks:
        print(f"  {c}")
    ok = not fails and (not warns if strict else True)
    if not ok:
        raise SystemExit(1 if fails else 2)
    return {"passed": len(oks), "warnings": len(warns), "failures": len(fails)}


def run(*, seed=0, device=None, out_root="runs", quick=False, final=False,
        allow_dirty=False, require_final=False, strict=False, stopping=False):
    return build(out_root=out_root, require_final=require_final, strict=strict,
                 stopping=stopping)
