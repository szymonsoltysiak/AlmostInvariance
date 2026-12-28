"""Gate G6: regenerate every .dat / .tex / .csv in manuscript_v2/data/ from saved logs.

Reads only manuscript_v2/logs/**.json (no data, no models, no randomness), so the
output is a deterministic function of the logs.  Missing inputs are skipped and
listed in data/EXPORT_MANIFEST.json.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mafw  # noqa: E402

LOG, DATA = mafw.LOG_DIR, mafw.DATA_DIR
MANIFEST = {"written": {}, "skipped": {}}
BUDGETS = ["1.02", "1.05", "1.15", "1.35", "1.75", "2.5"]


def J(rel):
    p = os.path.join(LOG, rel)
    return json.load(open(p)) if os.path.exists(p) else None


def write(name, text):
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, name), "w") as f:
        f.write(text)
    MANIFEST["written"][name] = hashlib.sha256(text.encode()).hexdigest()[:16]


def dat(name, header, rows):
    lines = ["# " + " ".join(header)] + [" ".join(_fmt(v) for v in r) for r in rows]
    write(name, "\n".join(lines) + "\n")


def csvw(name, header, rows):
    import io
    b = io.StringIO()
    w = csv.writer(b, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow([_fmt(v) for v in r])
    write(name, b.getvalue())


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def pm(d, k=4):
    if not d:
        return "--"
    sd = d.get("sd")
    return f"{d['mean']:.{k}f}" + ("" if sd is None or sd != sd else f" $\\pm$ {sd:.{k}f}")


def ci(p, k=4):
    if not p or "ci95" not in p:
        return "--"
    return f"{p['mean']:+.{k}f} [{p['ci95'][0]:+.{k}f}, {p['ci95'][1]:+.{k}f}]"


def tex_table(name, caption, label, cols, rows, note=None):
    body = [r"\begin{table}[t]", r"\centering", r"\small",
            r"\caption{" + caption + "}", r"\label{" + label + "}",
            r"\begin{tabular}{" + "l" + "r" * (len(cols) - 1) + "}", r"\toprule",
            " & ".join(cols) + r" \\", r"\midrule"]
    body += [" & ".join(str(c) for c in r) + r" \\" for r in rows]
    body += [r"\bottomrule", r"\end{tabular}"]
    if note:
        body += [r"\par\smallskip\footnotesize " + note]
    body += [r"\end{table}"]
    write(name, "\n".join(body) + "\n")


# ---------------------------------------------------------------------------

def stage_a():
    g = J("stage_a_gates.json")
    if g:
        s = g["summary"]
        tex_table("stageA_gates.tex", "Stage A correctness gates (G0, G2): number of automated checks.",
                  "tab:stageA-gates", ["gate", "checks", "failed"],
                  [["G0 (symmetry, exact support, conventions)",
                    sum(k.startswith("G0") for k in g["checks"]), sum(f.startswith("G0") for f in s["failed"])],
                   ["G2 (dense vs.\\ sparse equivalence)",
                    sum(k.startswith("G2") for k in g["checks"]), sum(f.startswith("G2") for f in s["failed"])]])
    else:
        MANIFEST["skipped"]["stageA_gates.tex"] = "no stage_a_gates.json"
    lat = J("stage_a_latency.json")
    if lat:
        rows = []
        for p, r in lat["points"].items():
            for B in (1, 8, 32, 128, 256):
                for s in ("dense", "dynamic", "bucketed"):
                    x = r[f"B={B}/{s}"]
                    rows.append([p, r["mean_n_eval_pool"], B, s, x["median_ms"], x["p25_ms"], x["p75_ms"]])
        csvw("stageA_latency.csv", ["point", "mean_N_eval", "B", "strategy", "median_ms", "p25_ms", "p75_ms"], rows)
        sel = ["hard", "sparsemax@1.35", "smooth@1.35", "sparsemax@2.5", "uniform"]
        trows = []
        for p in sel:
            r = lat["points"][p]
            trows.append([p.replace("@", " @ "), f"{r['mean_n_eval_pool']:.2f}"]
                         + [f"{r[f'B={B}/dense']['median_ms']:.1f}/{r[f'B={B}/dynamic']['median_ms']:.1f}/"
                            f"{r[f'B={B}/bucketed']['median_ms']:.1f}" for B in (1, 32, 256)])
        tex_table("stageA_latency.tex",
                  "Warm CUDA-event latency (ms, median; dense/dynamic/bucketed). The GPU was shared with an "
                  "unrelated job at $\\approx$100\\% utilisation, so absolute values are inflated; every "
                  "host synchronisation costs roughly one foreign time slice.",
                  "tab:stageA-latency", ["operating point", "$\\mathbb{E}[N]$", "$B=1$", "$B=32$", "$B=256$"], trows)


def c1():
    m = J("c1/c1_metrics.json")
    if not m:
        MANIFEST["skipped"]["c1"] = "no c1 metrics"; return
    S, P = m["summary"], m["paired_auroc"]
    rows = []
    for k in ("sparsemax", "smooth", "randalloc", "histalloc", "oracle"):
        for b in BUDGETS:
            n = f"{k}@{b}"
            rows.append([k, float(b), S[n]["mean_n_eval_test"]["mean"], S[n]["auroc"]["mean"],
                         S[n]["auroc"]["sd"], S[n]["R_t_mean"]["mean"]])
    for n, b in (("hard", 1.0), ("uniform", 4.0), ("softmax", 4.0)):
        rows.append([n, b, S[n]["mean_n_eval_test"]["mean"], S[n]["auroc"]["mean"], S[n]["auroc"]["sd"],
                     S[n]["R_t_mean"]["mean"]])
    dat("pcam_panelA_frozen.dat", ["method", "budget", "EN_test", "auroc_mean", "auroc_sd", "Rt_mean"], rows)
    trows = [["Hard $C_4$", "1.00", pm(S["hard"]["auroc"]), "--", "--"],
             ["Uniform 4-pass", "4.00", pm(S["uniform"]["auroc"]), "--", "--"],
             ["Dense softmax", "4.00", pm(S["softmax"]["auroc"]), "--", "--"]]
    for b in BUDGETS:
        for k, lab in (("sparsemax", "Sparsemax"), ("smooth", "Smooth $C^2$")):
            n = f"{k}@{b}"
            trows.append([f"{lab} @ {b}", f"{S[n]['mean_n_eval_test']['mean']:.3f}", pm(S[n]["auroc"]),
                          ci(P[f"{n} - randalloc@{b}"]), ci(P[f"{n} - uniform"])])
    tex_table("pcam_c1_frozen.tex",
              "Stage C1, frozen augmentation-trained CNN (5 seeds, Protocol A). Test AUROC mean $\\pm$ sd and "
              "seed-paired differences (95\\% $t$-CI) against the orbit-consistent randomized allocation "
              "control at the same budget and against uniform 4-pass averaging.",
              "tab:pcam-c1", ["method", "$\\mathbb{E}_{test}[N]$", "AUROC", "$\\Delta$ vs.\\ random alloc.",
                              "$\\Delta$ vs.\\ uniform"], trows,
              note=f"Gate G3: {m['gate_G3']['n_points_checked']} operating points, "
                   f"{m['gate_G3']['envelope_violations']} envelope violations, "
                   f"{m['gate_G3']['R_bound_violations']} $R_t$ bound violations. "
                   "Spearman$(g, D_{\\phi,\\mathrm{full}})$ per seed: "
                   + ", ".join(f"{m['per_seed'][s]['test']['diagnostics']['spearman_g_Dfull']:+.3f}"
                               for s in sorted(m["per_seed"])))
    lat = J("stage_a_latency.json")
    if lat:
        rows = []
        for n in ["hard", "uniform", "softmax"] + [f"{k}@{b}" for k in ("sparsemax", "smooth", "randalloc")
                                                   for b in BUDGETS]:
            r = lat["points"].get(n)
            if not r:
                continue
            rows.append([n, r["mean_n_eval_pool"], S[n]["auroc"]["mean"],
                         r["B=256/dense"]["median_ms"], r["B=256/dynamic"]["median_ms"],
                         r["B=256/bucketed"]["median_ms"], r["B=1/dense"]["median_ms"],
                         r["B=1/bucketed"]["median_ms"]])
        dat("pcam_panelB_latency.dat", ["method", "EN", "auroc_mean", "B256_dense_ms", "B256_dynamic_ms",
                                        "B256_bucketed_ms", "B1_dense_ms", "B1_bucketed_ms"], rows)
    occ = J("pcam_occupancy.json")
    if occ:
        for split in ("val", "test"):
            dat(f"pcam_panelC_occupancy_{split}.dat",
                ["t", "t_over_C", "F", "F_2t", "EN_sparsemax_minus1", "EN_smooth_minus1", "3F"],
                [[r["t"], r["t_over_C"], r["F"], r["F_2t"], r["EN_sparsemax_minus1"], r["EN_smooth_minus1"],
                  r["3F"]] for r in occ[split]])
    sens = J("c1/c1_sensitivity.json")
    if sens:
        rows = []
        names = sorted({k.split("/")[2] for k in sens["results"]})
        for n in names:
            for subset in ("random", "low_margin"):
                vals = {kind: [] for kind in ("random", "tie", "pgd")}
                reach = []
                for s in range(5):
                    r = sens["results"].get(f"seed{s}/{subset}/{n}/r=0.1")
                    if r:
                        for kind in vals:
                            vals[kind].append(r[kind]["max"])
                        reach.append(r["tie_reached_frac"])
                if vals["tie"]:
                    import numpy as np
                    rows.append([n, subset, len(vals["tie"]), float(np.mean(vals["random"])), float(np.mean(vals["tie"])),
                                 float(np.mean(vals["pgd"])), float(np.mean(reach)),
                                 S.get(n, {}).get("auroc", {}).get("mean", float("nan"))])
        dat("pcam_panelD_sensitivity.dat", ["method", "subset", "n_seeds", "S_random_r0.1_max", "S_tie_r0.1_max",
                                            "S_pgd_r0.1_max", "tie_reached_frac", "auroc_mean"], rows)
        full = []
        for k, r in sorted(sens["results"].items()):
            seed, subset, n, rr = k.split("/")
            full.append([seed, subset, n, rr] + [r[kind][st] for kind in ("random", "tie", "pgd")
                                                 for st in ("mean", "p99", "max")] + [r["tie_reached_frac"]])
        csvw("pcam_c1_sensitivity_full.csv", ["seed", "subset", "method", "radius"]
             + [f"{kind}_{st}" for kind in ("random", "tie", "pgd") for st in ("mean", "p99", "max")]
             + ["tie_reached_frac"], full)


def c2():
    for track in ("controlled", "legacy"):
        m = J(f"c2/c2_{track}.json")
        if not m:
            MANIFEST["skipped"][f"c2_{track}"] = "missing"; continue
        S, P = m["summary"], m["paired_auroc"]
        rows = [[a, S[a]["n_seeds"], S[a]["test_mean_n_eval"]["mean"], S[a]["train_evals_per_sample"]["mean"],
                 S[a]["test_auroc"]["mean"], S[a]["test_auroc"]["sd"], S[a]["test_accuracy"]["mean"]]
                for a in S]
        csvw(f"pcam_c2_{track}_arms.csv", ["arm", "n_seeds", "EN_test", "train_evals_per_sample",
                                            "auroc_mean", "auroc_sd", "acc_mean"], rows)
        dat(f"pcam_panelA_trained_{track}.dat", ["arm", "EN_test", "auroc_mean", "auroc_sd"],
            [[a, S[a]["test_mean_n_eval"]["mean"], S[a]["test_auroc"]["mean"], S[a]["test_auroc"]["sd"]] for a in S])
        trows = [[a.replace("_", " ").replace("@", " @ "), S[a]["n_seeds"],
                  f"{S[a]['test_mean_n_eval']['mean']:.2f}", f"{S[a]['train_evals_per_sample']['mean']:.2f}",
                  pm(S[a]["test_auroc"])] for a in S]
        tex_table(f"pcam_c2_{track}.tex",
                  f"Stage C2 ({'Track B-Controlled, GroupNorm in every arm' if track == 'controlled' else 'Track B-Legacy, BatchNorm with a shared 500-step top-1 warm-up then frozen running statistics'}). "
                  "Test AUROC mean $\\pm$ sd over paired seeds; $\\mathbb{E}[N]$ at test and encoder "
                  "evaluations per training sample.",
                  f"tab:pcam-c2-{track}", ["arm", "seeds", "$\\mathbb{E}_{test}[N]$", "train evals",
                                           "AUROC"], trows)
        pe = m.get("primary_endpoint")
        if pe:
            sec = pe["secondary"]
            write(f"pcam_primary_endpoint_{track}.tex",
                  "% generated by export_artifacts.py -- primary pre-specified endpoint\n"
                  f"\\newcommand{{\\PrimaryDeltaAUROC{track.capitalize()}}}{{{pe['mean']:+.4f}}}\n"
                  f"\\newcommand{{\\PrimaryCI{track.capitalize()}}}{{[{pe['ci95_two_sided'][0]:+.4f}, {pe['ci95_two_sided'][1]:+.4f}]}}\n"
                  f"\\newcommand{{\\PrimaryLCB{track.capitalize()}}}{{{pe['lcb95_one_sided']:+.4f}}}\n"
                  f"\\newcommand{{\\PrimarySeeds{track.capitalize()}}}{{{pe['n_seeds']}}}\n"
                  f"\\newcommand{{\\PrimaryNoninferior{track.capitalize()}}}{{{'yes' if pe['noninferior'] else 'no'}}}\n"
                  + "".join(f"% {k}: {ci(v)}\n" for k, v in sec.items() if v))
        if track == "controlled":
            import numpy as np
            drows = []
            for arm, rule in (("hard", "hard"), ("sparsemax_pred@1.35", "sparsemax@1.35"),
                              ("smooth_pred@1.35", "smooth@1.35"), ("uniform", "uniform"),
                              ("randalloc@1.35", "randalloc@1.35")):
                sj = J(f"c1/c2_{arm.replace('@', '_at_')}_sensitivity.json")
                if not sj:
                    continue
                for subset in ("random", "low_margin"):
                    rs = [sj["results"].get(f"seed{x}/{subset}/{rule}/r=0.1") for x in range(5)]
                    rs = [r for r in rs if r]
                    if rs:
                        drows.append([arm, subset, len(rs)] + [float(np.mean([r[k]["max"] for r in rs]))
                                                               for k in ("random", "tie", "pgd")]
                                     + [S[arm]["test_auroc"]["mean"]])
            if drows:
                dat("pcam_panelD_trained.dat", ["arm", "subset", "n_seeds", "S_random_r0.1_max",
                                                "S_tie_r0.1_max", "S_pgd_r0.1_max", "auroc_mean"], drows)
        prow = [[k, v["n"], v["mean"], v.get("sd", float("nan")), *(v.get("ci95") or [float("nan")] * 2),
                 v.get("lcb95_one_sided", float("nan"))] for k, v in P.items()]
        csvw(f"pcam_c2_{track}_paired.csv", ["comparison", "n", "mean", "sd", "ci_lo", "ci_hi", "lcb95"], prow)


def c3():
    pr = J("c3/c3_probe.json")
    if pr:
        trows = []
        for kind in ("linear", "mlp"):
            S, P = pr["results"][kind]["summary"], pr["results"][kind]["paired_auroc"]
            for n in ["hard", "uniform"] + [f"sparsemax@{b}" for b in ("1.15", "1.35", "2.5")] + ["randalloc@1.35"]:
                ref = P.get(f"{n} - randalloc@{n.split('@')[1]}") if n.startswith("sparsemax") else None
                trows.append([f"{kind} probe", n.replace("@", " @ "), f"{S[n]['mean_n_eval_test']['mean']:.2f}",
                              pm(S[n]["auroc"]), ci(ref) if ref else "--"])
        tex_table("pcam_c3_probe.tex", "Stage C3(i): frozen ImageNet ConvNeXt-Tiny features + $C_4$-augmented "
                  "probe (5 seeds); seed-paired $\\Delta$AUROC vs.\\ randomized allocation at equal budget.",
                  "tab:pcam-c3-probe", ["backbone", "operating point", "$\\mathbb{E}[N]$", "AUROC",
                                        "$\\Delta$ vs.\\ random alloc."], trows)
    ft = J("c3/c3_finetune.json")
    if ft:
        S = ft["summary"]
        tex_table("pcam_c3_finetune.tex", "Stage C3(ii): end-to-end ConvNeXt-Tiny fine-tuning on PCam "
                  "(paired seeds). Matched-update arms use 2{,}000 steps; uniform\\_mc uses 500 (matched compute).",
                  "tab:pcam-c3-ft", ["arm", "seeds", "$\\mathbb{E}_{test}[N]$", "train evals", "AUROC"],
                  [[a.replace("_", " ").replace("@", " @ "), S[a]["n_seeds"], f"{S[a]['test_mean_n_eval']['mean']:.2f}",
                    f"{S[a]['train_evals_per_sample']['mean']:.2f}", pm(S[a]["test_auroc"])] for a in S])
        csvw("pcam_c3_finetune_paired.csv", ["comparison", "n", "mean", "sd", "ci_lo", "ci_hi", "lcb95"],
             [[k, v["n"], v["mean"], v.get("sd", float("nan")), *(v.get("ci95") or [float("nan")] * 2),
               v.get("lcb95_one_sided", float("nan"))] for k, v in ft["paired_auroc"].items()])


def d2():
    d = J("d2/d2_bounds.json")
    if not d:
        MANIFEST["skipped"]["d2"] = "missing"; return
    import numpy as np
    rows = []
    for arm in ("A", "B", "C"):
        for L in (2, 4, 8, 16, 32, 64):
            v = [d["learned"][f"{arm}/L={L}/seed{s}"] for s in range(5) if d["learned"].get(f"{arm}/L={L}/seed{s}")]
            if v:
                rows.append([arm, L, float(np.mean([x["mean"] for x in v])), float(np.std([x["mean"] for x in v], ddof=1)),
                             float(np.max([x["lip_empirical"] for x in v])), len(v)])
    dat("d2_learned_bounds.dat", ["arm", "L", "E_mean", "E_sd", "lip_emp_max", "n_seeds"], rows)
    dat("d2_hopf_clip.dat", ["t", "E_mc", "E_exact", "lip_emp"],
        [[float(k.split("=")[1]), v["mean"], v["exact_t2_over_3"], v["lip_empirical"]]
         for k, v in d["analytic"].items() if k.startswith("D/")])
    dat("d2_c2_clip.dat", ["a", "E_mc", "lip_emp"],
        [[float(k.split("=")[1]), v["mean"], v["lip_empirical"]] for k, v in d["analytic"].items() if k.startswith("C2clip/")])
    dat("d2_planar_E.dat", ["t", "E_direct", "lip_cert_direct", "lip_emp_direct", "E_axis_sign", "lip_emp_axis_sign",
                            "F_v", "P_m3", "P_gap"],
        [[float(t), r["direct_vector"]["E"], r["direct_vector"]["lip_cert"], r["direct_vector"]["lip_emp_max"],
          r["axis_sign_attenuated"]["E"], r["axis_sign_attenuated"]["lip_emp_max"], r["F_v(t)"], r["P(|m3|<t)"],
          r["P(gap<t)"]] for t, r in d["planar_E"].items()])
    sl = d["slopes_L>=4"]
    tex_table("d2_rates.tex", "Stage D2: fitted log--log slopes of expected orbit distortion (learned arms: "
              "vs.\\ certified Lipschitz budget $L\\in[4,64]$, mean $\\pm$ sd over 5 seeds; analytic arms vs.\\ $t$).",
              "tab:d2-rates", ["construction", "slope"],
              [["A: $C_2$ exact 2-point (learned)", f"{sl['A']['mean']:.2f} $\\pm$ {sl['A']['sd']:.2f}"],
               ["B: $C_2$ Veronese (learned)", f"{sl['B']['mean']:.2f} $\\pm$ {sl['B']['sd']:.2f}"],
               ["C: $SO(2)$ Hermitian (learned)", f"{sl['C']['mean']:.2f} $\\pm$ {sl['C']['sd']:.2f}"],
               ["$C_2$ analytic clip (vs.\\ $a$)", f"{sl['C2clip/vs_a']:.2f}"],
               ["D: Hopf clip (vs.\\ $t$)", f"{sl['D/vs_t']:.2f}"],
               ["E: direct cubic vector (vs.\\ $t$)", f"{sl['E/direct_vector/vs_t']:.2f}"],
               ["E: attenuated eigenaxis+sign (vs.\\ $t$)", f"{sl['E/axis_sign_attenuated/vs_t']:.2f}"],
               ["E: direct cubic vector (vs.\\ empirical Lip)", f"{sl['E/direct_vector/vs_lip_emp']:.2f}"],
               ["E: attenuated eigenaxis+sign (vs.\\ empirical Lip)", f"{sl['E/axis_sign_attenuated/vs_lip_emp']:.2f}"]])


def e():
    import glob
    import numpy as np
    for mol in ("benzene", "ethanol"):
        files = sorted(glob.glob(os.path.join(LOG, "e", "train", f"{mol}_*_seed*.json")))
        if not files:
            MANIFEST["skipped"][f"e_{mol}"] = "missing"; continue
        by = {}
        for f in files:
            r = json.load(open(f))
            by.setdefault(r["arm"], []).append(r)
        rows, trows = [], []
        arm_labels = {"ecse": "pair-frame ens.\\ (ECSE-style)"}
        for arm in ("raw_aug", "hard", "zerofade", "sparsemax", "smooth", "ecse", "dist"):
            if arm not in by:
                continue
            v = by[arm]
            fm = [x["test"]["force_mae_meV_per_A"] for x in v]
            em = [x["test"]["energy_mae_meV"] for x in v]
            eq = max(x["equivariance"]["max_rel_force_err"] for x in v)
            default_n = float("nan") if arm == "ecse" else 1.0
            n = [x["test"].get("mean_n_eval_test", default_n) for x in v]
            ncand = [x["test"].get("n_candidate_frames_test") for x in v if x["test"].get("n_candidate_frames_test")]
            rows.append([arm, len(v), float(np.mean(em)), float(np.std(em, ddof=1)) if len(v) > 1 else float("nan"),
                         float(np.mean(fm)), float(np.std(fm, ddof=1)) if len(v) > 1 else float("nan"),
                         float(np.mean(n)), eq])
            n_str = (f"{np.mean(n):.1f}/{int(round(np.mean(ncand)))}" if (arm == "ecse" and ncand)
                     else ("--" if np.isnan(np.mean(n)) else f"{np.mean(n):.2f}"))
            trows.append([arm_labels.get(arm, arm.replace("_", " ")), len(v), f"{np.mean(em):.1f}", f"{np.mean(fm):.0f}"
                          + (f" $\\pm$ {np.std(fm, ddof=1):.0f}" if len(v) > 1 else ""), n_str, f"{eq:.0e}"])
        gt0 = J(f"e/{mol}_gates.json") or {}
        fd0 = gt0.get("frame_diagnostics_train", {})
        if "zero_force_baseline_force_mae_meV_per_A" in fd0:
            trows.append(["\\emph{zero-force / constant-energy baseline}", "--",
                          f"{fd0['constant_energy_baseline_energy_mae_meV']:.1f}",
                          f"{fd0['zero_force_baseline_force_mae_meV_per_A']:.0f}", "--", "--"])
        csvw(f"e_{mol}_arms.csv", ["arm", "n_seeds", "energy_mae_meV", "energy_mae_sd", "force_mae_meV_A",
                                    "force_mae_sd", "EN_test", "max_rel_equivariance_err"], rows)
        tex_table(f"e_{mol}.tex", f"Stage E, rMD17 {mol}: test energy / force MAE (meV, meV/\\AA), "
                  "mean $\\pm$ sd over seeds; $\\mathbb{E}[N]$ = frame evaluations; max relative force-equivariance error.",
                  f"tab:e-{mol}", ["arm", "seeds", "E MAE", "F MAE", "$\\mathbb{E}[N]$", "equiv.\\ err"], trows)
        nve = J(f"e/{mol}_nve.json")
        if nve:
            nrows = []
            for k, r in sorted(nve.items()):
                nrows.append([r["arm"], r["seed"], r["dt_fs"], r["n_steps"], r["exploded_frac"],
                              r["abs_drift_0.5ps_eV_median"], r["abs_drift_end_eV_median"],
                              r.get("multi_branch_step_frac", ""), r.get("support_transitions_per_traj_mean", ""),
                              r.get("mean_step_|dE|_multi_branch", ""), r.get("mean_step_|dE|_single_frame", ""),
                              r.get("eigengap_near_degenerate_visit_frac", ""), r.get("time_to_explosion_ps_median", "")])
            agg = []
            for arm in ("raw_aug", "hard", "zerofade", "sparsemax", "smooth", "ecse", "dist"):
                for dt in (0.25, 0.5, 1.0):
                    rs = [nve.get(f"{arm}/seed{x}/dt={dt}") for x in range(5)]
                    rs = [r for r in rs if r]
                    if not rs:
                        continue
                    g = lambda k: [r[k] for r in rs if r.get(k) is not None and r[k] == r[k]]  # noqa: E731
                    mm = lambda k, fn=np.mean: (f"{fn(g(k)):.3g}" if g(k) else "--")  # noqa: E731
                    agg.append([arm_labels.get(arm, arm.replace("_", " ")), dt, mm("exploded_frac"),
                                mm("time_to_explosion_ps_median", np.median), mm("abs_drift_end_eV_median", np.median),
                                mm("multi_branch_step_frac"), mm("support_transitions_per_traj_mean"),
                                mm("mean_step_|dE|_multi_branch"), mm("mean_step_|dE|_single_frame"),
                                mm("eigengap_near_degenerate_visit_frac")])
            tex_table(f"e_{mol}_nve.tex", f"Stage E NVE, rMD17 {mol}: fixed 2\\,ps duration at "
                      "$\\Delta\\tau\\in\\{0.25,0.5,1\\}$\\,fs (5 seeds $\\times$ 5 initial conditions $\\times$ "
                      "$T\\in\\{100,300\\}$\\,K). Exploded: $|E_{tot}-E_{tot}(0)|>10$\\,eV or non-finite; "
                      "time to explosion is censored at 2\\,ps; drift is over surviving trajectories; crossing "
                      "counters use alive steps only.", f"tab:e-{mol}-nve",
                      ["arm", "$\\Delta\\tau$", "expl.", "$t_{expl}$ (ps)", "drift (eV)", "multi-branch",
                       "transitions", "$|\\Delta E|$ multi", "$|\\Delta E|$ single", "eig.\\ visits"], agg)
            csvw(f"e_{mol}_nve.csv", ["arm", "seed", "dt_fs", "n_steps", "exploded_frac", "drift_0.5ps_eV",
                                       "drift_2ps_eV", "multi_branch_frac", "support_transitions", "step_dE_multi",
                                       "step_dE_single", "eig_near_degenerate_frac", "time_to_explosion_ps"], nrows)
        gt = J(f"e/{mol}_gates.json")
        if gt:
            ts = gt.get("transition_summary", {})
            fd = gt.get("frame_diagnostics_train", {})
            tex_table(f"e_{mol}_gates.tex", f"Gate G5, rMD17 {mol}: force jump $\\max_a\\|F(s^*+h)-F(s^*-h)\\|$ "
                      "(eV/\\AA) across bisected $V_4$ support transitions away from $\\Sigma_{eig}$ (median over "
                      "transitions), and eigenframe consistency diagnostics.", f"tab:e-{mol}-g5",
                      ["quantity", "value"],
                      [[f"{a}: transitions found", ts[a]["n_transitions"]] for a in ts]
                      + [[f"{a}: median jump, $h=10^{{-4}}$", f"{ts[a]['median_jump_h=1e-4']:.2e}"] for a in ts]
                      + [[f"{a}: median jump, $h=10^{{-9}}$", f"{ts[a]['median_jump_h=1e-9']:.2e}"] for a in ts]
                      + [["max rel.\\ force-equivariance error (invariant arms)",
                          f"{max(v['max_rel_force_err'] for k, v in gt['equivariance'].items() if k != 'raw_aug'):.1e}"],
                         ["$V_4$ hard-choice histogram (train)", str(fd.get("v4_choice_histogram"))],
                         ["canonical-coordinate spread / Kabsch-aligned spread (\\AA)",
                          f"{fd.get('canonical_coord_std_median_A', float('nan')):.3f} / {fd.get('kabsch_aligned_coord_std_median_A', float('nan')):.3f}"]])


def main():
    for f in (stage_a, c1, c2, c3, d2, e):
        try:
            f()
        except Exception as ex:                       # never hide a failure: record it
            MANIFEST["skipped"][f.__name__] = f"error: {ex!r}"
    tabs = sorted(k for k in MANIFEST["written"] if k.endswith(".tex") and not k.startswith("pcam_primary"))
    write("ALL_TABLES.tex", "% generated: every exported table, for a standalone compile check\n"
          + "".join(f"\\input{{data/{t[:-4]}}}\n\\clearpage\n" for t in tabs)
          + "".join(f"\\input{{data/{t[:-4]}}}\n" for t in sorted(MANIFEST["written"])
                    if t.startswith("pcam_primary")))
    MANIFEST["note"] = "All files regenerate deterministically from manuscript_v2/logs/*.json via this script."
    write("EXPORT_MANIFEST.json", json.dumps(MANIFEST, indent=1, sort_keys=True) + "\n")
    print(json.dumps(MANIFEST, indent=1))


if __name__ == "__main__":
    main()
