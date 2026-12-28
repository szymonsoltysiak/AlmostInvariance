"""Stage C2 analysis (Gate G4) and the model-free occupancy curves for panel C.

  python stage_c2_analysis.py occupancy   # t-grid: F(t), E[N^Delta]-1, E[N^sm]-1, [F,3F]
  python stage_c2_analysis.py c2          # per-arm metrics, primary endpoint, paired CIs
  python stage_c2_analysis.py c3          # same for the ConvNeXt fine-tuning grid

Primary pre-specified endpoint (INSTRUCTIONS §5.3): at the locked validation budget
E_val[N] = 1.35, Delta_AUROC = AUROC(Sparsemax Pred @1.35) - AUROC(Uniform 4-Pass, 5,000
steps), 5 paired seeds; paired two-sided 95% t-CI and one-sided 95% lower confidence
bound against the noninferiority margin -0.005.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mafw  # noqa: E402
import pcam_data  # noqa: E402
import pcam_metrics as PM  # noqa: E402
import stage_c_calibrate  # noqa: E402
from pcam_train import arm_spec, frame_weights  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
NI_MARGIN = -0.005
CONTROLLED = (["raw", "aug", "hard", "zerofade", "softmax_rep", "softmax_pred", "uniform",
               "uniform_mc", "invariant2d"]
              + [f"{b}@{x}" for b in ("sparsemax_rep", "sparsemax_pred", "smooth_pred", "randalloc")
                 for x in ("1.05", "1.35", "2.5")])
LEGACY = ["hard", "aug", "sparsemax_pred@1.35", "uniform"]


def occupancy():
    th = stage_c_calibrate.load()
    out = {"C_PCam": mafw.C_PCAM}
    for split in ("val", "test"):
        _, m = pcam_data.load(split)
        s = torch.from_numpy(m["scores"])
        gaps = mafw.ordered_gaps(s)
        rows = []
        for t in np.geomspace(1e-6, 3e-2, 80):
            F = float((gaps[:, 0] < t).double().mean())
            nd = float(mafw.n_eval(mafw.sparsemax_weights(s, t)).double().mean()) - 1
            ns = float((gaps < t).double().sum(-1).mean())
            rows.append({"t": float(t), "t_over_C": float(t / mafw.C_PCAM), "F": F,
                         "F_2t": float((gaps[:, 0] < 2 * t).double().mean()),
                         "EN_sparsemax_minus1": nd, "EN_smooth_minus1": ns, "3F": 3 * F,
                         "envelope_holds": bool(F <= nd + 1e-12 and nd <= 3 * F + 1e-12
                                                and F <= ns + 1e-12 and ns <= 3 * F + 1e-12)})
        out[split] = rows
        out[f"{split}_envelope_violations"] = sum(not r["envelope_holds"] for r in rows)
        g = gaps[:, 0].numpy()
        out[f"{split}_margin_quantiles"] = {str(q): float(np.quantile(g, q))
                                            for q in (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9)}
    out["thresholds_sha256"] = th["content_sha256"]
    mafw.dump_json(out, os.path.join(mafw.LOG_DIR, "pcam_occupancy.json"))
    print({k: v for k, v in out.items() if "violations" in k})


def _native_h(spec, L, meta):
    if L.ndim == 2:
        return L
    if spec["kind"] == "plain":
        return L[:, 0]
    s = torch.from_numpy(meta["scores"])
    w = frame_weights(spec, s, torch.from_numpy(meta["u"])).numpy()
    return (w[..., None] * L).sum(1)


def analyse(track, arms, eval_root, train_log_root, tag, th):
    _, mv = pcam_data.load("val")
    _, mt = pcam_data.load("test")
    per = {}
    for arm in arms:
        spec = arm_spec(arm, th)
        a_tag = arm.replace("@", "_at_")
        for seed in SEEDS:
            ev = os.path.join(eval_root, a_tag, f"seed{seed}.npz")
            lg = os.path.join(train_log_root, f"{a_tag}_seed{seed}.json")
            if not (os.path.exists(ev) and os.path.exists(lg)):
                continue
            z = np.load(ev)
            info = json.load(open(lg))
            r = {"train": {k: info.get(k) for k in ("encoder_evals_per_sample", "train_seconds",
                                                     "median_step_seconds", "steps", "final_loss",
                                                     "init_state_hash", "head_init_hash", "n_params")}}
            for split, meta in (("val", mv), ("test", mt)):
                L = z[split].astype(np.float64)
                h = _native_h(spec, L, meta)
                y = meta["y"]
                r[split] = {"auroc": mafw.auroc(h[:, 1] - h[:, 0], y),
                            "accuracy": float(((h[:, 1] > h[:, 0]).astype(int) == y).mean())}
                if spec["kind"] == "frame":
                    if spec["weights"] in ("softmax", "uniform"):
                        r[split]["mean_n_eval"] = 4.0
                    else:
                        w = frame_weights(spec, torch.from_numpy(meta["scores"]),
                                          torch.from_numpy(meta["u"])).numpy()
                        r[split]["mean_n_eval"] = float((w > 0).sum(-1).mean())
                else:
                    r[split]["mean_n_eval"] = 1.0
                if L.ndim == 3:                       # dense inference sweep on this checkpoint
                    D_full, h_full, diag = PM.frame_diagnostics(meta, L)
                    sweep = {}
                    names = ["hard", "uniform"] + [f"{k}@{b}" for b in th["budgets"]
                                                   for k in ("sparsemax", "smooth", "randalloc")]
                    if split == "test":
                        names += [f"oracle@{b}" for b in th["budgets"]]
                    for n in names:
                        op, _ = PM.operating_point(th, meta, L, n, D_full, h_full)
                        sweep[n] = {k: op[k] for k in ("auroc", "accuracy", "mean_n_eval")}
                        sweep[n]["R_t_mean"] = op["R_t"]["mean"]
                        sweep[n]["R_bound_violations"] = op["R_bound_violations"]
                    r[split]["inference_sweep"] = sweep
                    r[split]["spearman_g_Dfull"] = diag["spearman_g_Dfull"]
            per.setdefault(arm, {})[seed] = r
    auc = lambda a: {s: v["test"]["auroc"] for s, v in per.get(a, {}).items()}  # noqa: E731
    summ = {}
    for arm, d in per.items():
        summ[arm] = {"test_auroc": PM.mean_sd({s: v["test"]["auroc"] for s, v in d.items()}),
                     "test_accuracy": PM.mean_sd({s: v["test"]["accuracy"] for s, v in d.items()}),
                     "test_mean_n_eval": PM.mean_sd({s: v["test"]["mean_n_eval"] for s, v in d.items()}),
                     "val_mean_n_eval": PM.mean_sd({s: v["val"]["mean_n_eval"] for s, v in d.items()}),
                     "train_evals_per_sample": PM.mean_sd({s: v["train"]["encoder_evals_per_sample"] or 1.0
                                                           for s, v in d.items()}),
                     "train_seconds": PM.mean_sd({s: v["train"]["train_seconds"] for s, v in d.items()}),
                     "n_seeds": len(d)}
    paired = {}

    def pair(a, b):
        if a in per and b in per and len(set(per[a]) & set(per[b])) >= 2:
            paired[f"{a} - {b}"] = PM.paired_summary(auc(a), auc(b))

    for x in ("1.05", "1.35", "2.5", "1.15"):
        for k in ("sparsemax_pred", "smooth_pred"):
            a = f"{k}@{x}"
            for ref in ("uniform", "uniform_mc", "hard", "aug", "raw", f"randalloc@{x}", "softmax_pred",
                        "invariant2d", "zerofade"):
                pair(a, ref)
        pair(f"randalloc@{x}", "uniform")
        pair(f"sparsemax_rep@{x}", "hard")
    pair("uniform", "hard"); pair("uniform_mc", "hard"); pair("aug", "hard"); pair("invariant2d", "hard")
    primary = None
    key = "sparsemax_pred@1.35 - uniform"
    if key in paired:
        p = paired[key]
        primary = {"definition": "AUROC(Sparsemax Pred @ E_val[N]=1.35) - AUROC(Uniform 4-Pass, "
                                 "matched-update)", "n_seeds": p["n"], "mean": p["mean"], "sd": p["sd"],
                   "ci95_two_sided": p.get("ci95"), "lcb95_one_sided": p.get("lcb95_one_sided"),
                   "noninferiority_margin": NI_MARGIN,
                   "noninferior": bool(p.get("lcb95_one_sided", -1) > NI_MARGIN),
                   "complete": p["n"] == len(SEEDS),
                   "secondary": {k: paired.get(k) for k in ("sparsemax_pred@1.35 - hard",
                                                            "sparsemax_pred@1.35 - randalloc@1.35")}}
    out = {"track": track, "summary": summ, "paired_auroc": paired, "primary_endpoint": primary,
           "per_seed": {a: {str(s): v for s, v in d.items()} for a, d in per.items()},
           "test_set_note": "reused PCam benchmark test split; thresholds locked on val",
           "thresholds_sha256": th["content_sha256"], "git_sha": mafw.git_sha()}
    mafw.dump_json(out, os.path.join(mafw.LOG_DIR, tag))
    if primary:
        print(track, "PRIMARY:", {k: primary[k] for k in ("n_seeds", "mean", "ci95_two_sided",
                                                         "lcb95_one_sided", "noninferior")})
    return out


def c2():
    th = stage_c_calibrate.load()
    root = os.path.join(mafw.REPO, "runs", "v3", "pcam", "eval")
    for track, arms in (("controlled", CONTROLLED), ("legacy", LEGACY)):
        analyse(track, arms, os.path.join(root, track),
                os.path.join(mafw.LOG_DIR, "pcam_train", track), f"c2/c2_{track}.json", th)


def c3():
    th = stage_c_calibrate.load()
    import stage_c3_pretrained as C3
    arms = ["raw", "aug", "hard", "sparsemax_pred@1.15", "sparsemax_pred@1.35", "randalloc@1.35",
            "uniform", "uniform_mc"]
    analyse("convnext_finetune", arms, os.path.join(C3.RUNS, "eval"),
            os.path.join(C3.OUT, "finetune"), "c3/c3_finetune.json", th)


if __name__ == "__main__":
    {"occupancy": occupancy, "c2": c2, "c3": c3}[sys.argv[1]]()
