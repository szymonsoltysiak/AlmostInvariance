"""Stage C1 -- frozen-backbone causal sweep (Protocol A, Gate G3).

  python stage_c1_frozen.py metrics       # operating points, controls, R_t, envelopes
  python stage_c1_frozen.py sensitivity   # S^random / S^tie / S^PGD at three radii

Backbones: the five augmentation-trained BN CNNs (track "baseline", encoder.eval()).
Thresholds: manuscript_v2/logs/pcam_thresholds.json (validation only, locked).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mafw  # noqa: E402
import pcam_data  # noqa: E402
import pcam_metrics as PM  # noqa: E402
import stage_c_calibrate  # noqa: E402
from models_v3 import SmallCNNv3  # noqa: E402
from pcam_train import paths  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
OUT = os.path.join(mafw.LOG_DIR, "c1")


def method_names(th):
    names = ["hard", "uniform", "softmax"]
    for b in th["budgets"]:
        names += [f"{k}@{b}" for k in ("sparsemax", "smooth", "randalloc", "histalloc", "oracle")]
    return names


def metrics(track="baseline", arm="aug", tag="c1"):
    th = stage_c_calibrate.load()
    _, mv = pcam_data.load("val")
    _, mt = pcam_data.load("test")
    per_seed = {}
    for seed in SEEDS:
        _, ev, _ = paths(track, arm, seed)
        if not os.path.exists(ev):
            print("missing", ev)
            continue
        z = np.load(ev)
        res = {"val": {}, "test": {}}
        for split, meta in (("val", mv), ("test", mt)):
            L = z[split].astype(np.float64)
            D_full, h_full, diag = PM.frame_diagnostics(meta, L)
            res[split]["diagnostics"] = diag
            res[split]["identity_single_pass_auroc"] = mafw.auroc(L[:, 0, 1] - L[:, 0, 0], meta["y"])
            for name in method_names(th):
                if split == "val" and name.startswith("oracle"):
                    continue
                res[split][name], _ = PM.operating_point(th, meta, L, name, D_full, h_full)
        per_seed[seed] = res
        print(f"seed {seed}: hard {res['test']['hard']['auroc']:.4f} uniform "
              f"{res['test']['uniform']['auroc']:.4f} sparsemax@1.35 "
              f"{res['test']['sparsemax@1.35']['auroc']:.4f} randalloc@1.35 "
              f"{res['test']['randalloc@1.35']['auroc']:.4f}", flush=True)
    # ---- gate G3 checks (both splits, every seed) ----
    gate = {"envelope_violations": 0, "smooth_identity_max_abs_diff": 0.0,
            "smooth_identity_pointwise_exact": True, "R_bound_violations": 0,
            "sparsemax_support_subset_smooth": True, "n_points_checked": 0}
    for seed, res in per_seed.items():
        for split in ("val", "test"):
            for name, r in res[split].items():
                if not isinstance(r, dict) or "auroc" not in r:
                    continue
                gate["n_points_checked"] += 1
                if "envelope" in r and not r["envelope"]["holds"]:
                    gate["envelope_violations"] += 1
                if "smooth_identity" in r:
                    gate["smooth_identity_max_abs_diff"] = max(
                        gate["smooth_identity_max_abs_diff"], r["smooth_identity"]["abs_diff"])
                    gate["smooth_identity_pointwise_exact"] &= r["smooth_identity"]["pointwise_exact"]
                gate["R_bound_violations"] += r["R_bound_violations"]
                if "support_subset_of_smooth_same_t" in r:
                    gate["sparsemax_support_subset_smooth"] &= r["support_subset_of_smooth_same_t"]
    gate["thresholds_locked_on"] = "val only (pcam_thresholds.json, sha256 " + th["content_sha256"][:16] + ")"
    gate["G3_pass"] = (gate["envelope_violations"] == 0 and gate["smooth_identity_max_abs_diff"] < 1e-12
                       and gate["smooth_identity_pointwise_exact"] and gate["R_bound_violations"] == 0
                       and gate["sparsemax_support_subset_smooth"] and len(per_seed) == len(SEEDS))
    # ---- across-seed summaries and paired differences ----
    summary = {}
    names = method_names(th) + ["identity"]
    for name in names:
        if name == "identity":
            vals = {s: r["test"]["identity_single_pass_auroc"] for s, r in per_seed.items()}
        else:
            vals = {s: r["test"][name]["auroc"] for s, r in per_seed.items()}
        summary[name] = {"auroc": PM.mean_sd(vals)}
        if name != "identity":
            summary[name]["mean_n_eval_test"] = PM.mean_sd(
                {s: r["test"][name]["mean_n_eval"] for s, r in per_seed.items()})
            summary[name]["accuracy"] = PM.mean_sd(
                {s: r["test"][name]["accuracy"] for s, r in per_seed.items()})
            summary[name]["R_t_mean"] = PM.mean_sd(
                {s: r["test"][name]["R_t"]["mean"] for s, r in per_seed.items()})
    paired = {}
    auc = lambda n: {s: r["test"][n]["auroc"] for s, r in per_seed.items()}  # noqa: E731
    for b in th["budgets"]:
        for k in ("sparsemax", "smooth"):
            a = f"{k}@{b}"
            paired[f"{a} - uniform"] = PM.paired_summary(auc(a), auc("uniform"))
            paired[f"{a} - hard"] = PM.paired_summary(auc(a), auc("hard"))
            paired[f"{a} - randalloc@{b}"] = PM.paired_summary(auc(a), auc(f"randalloc@{b}"))
            paired[f"{a} - histalloc@{b}"] = PM.paired_summary(auc(a), auc(f"histalloc@{b}"))
            paired[f"{a} - oracle@{b}"] = PM.paired_summary(auc(a), auc(f"oracle@{b}"))
        paired[f"randalloc@{b} - uniform"] = PM.paired_summary(auc(f"randalloc@{b}"), auc("uniform"))
    out = {"protocol": "A (frozen backbone, encoder.eval())", "backbone_track": track, "arm": arm,
           "gate_G3": gate, "summary": summary, "paired_auroc": paired,
           "per_seed": {str(k): v for k, v in per_seed.items()},
           "test_set_note": ("PCam test (32,754 balanced) is a reused benchmark test set from the "
                             "baseline study; thresholds locked on val before test evaluation."),
           "oracle_note": "prediction-disagreement oracle = non-deployable offline diagnostic ceiling",
           "git_sha": mafw.git_sha()}
    mafw.dump_json(out, os.path.join(OUT, f"{tag}_metrics.json"))
    print("G3:", gate)


# ---------------------------------------------------------------------------
# sensitivities
# ---------------------------------------------------------------------------

def _weights_diff(name, th, s, u=None):
    base, _, b = name.partition("@")
    if base in ("hard", "uniform"):
        return mafw.weights_for(base, s)
    if base == "softmax":
        return mafw.softmax_weights(s, th["softmax_tau"]["tau"])
    if base in ("sparsemax", "smooth"):
        return mafw.weights_for(base, s, th[base][b]["t"])
    if base == "randalloc":
        return mafw.random_allocation_weights(s, u, th["random_allocation_p"][b])
    raise ValueError(name)


def _hash_float(x):
    u8 = (x.detach().clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)
    return torch.tensor(mafw.orbit_hash_batch(u8), device=x.device)


def prob(model, x, name, th, need_grad=False):
    s = mafw.c4_scores(x)
    u = _hash_float(x) if name.startswith("randalloc") else None
    w = _weights_diff(name, th, s, u).float()
    h = mafw.dense_weighted_forward(model, mafw.c4_orbit(x), w)
    return torch.softmax(h, -1)[:, 1], s


def _proj(d, r):
    n = d.flatten(1).norm(dim=1).clamp_min(1e-30)
    return d * torch.clamp(r / n, max=1.0)[:, None, None, None]


def sensitivities(model, x, name, th, r, n_rand=8, n_tie=20, n_pgd=10, seed=0):
    g = torch.Generator(device=x.device).manual_seed(seed)
    with torch.no_grad():
        p0, s0 = prob(model, x, name, th)
    B = x.shape[0]
    # random
    s_rand = torch.zeros(B, device=x.device)
    with torch.no_grad():
        for _ in range(n_rand):
            d = torch.randn(x.shape, generator=g, device=x.device)
            d = d / d.flatten(1).norm(dim=1)[:, None, None, None] * r
            s_rand = torch.maximum(s_rand, (prob(model, x + d, name, th)[0] - p0).abs() / r)
    # tie-directed: projected descent on the score margin g(x + delta)
    d = torch.zeros_like(x)
    s_tie = torch.zeros(B, device=x.device)
    g0 = mafw.margin(s0)
    gmin = g0.clone()
    for _ in range(n_tie):
        d.requires_grad_(True)
        gm = mafw.margin(mafw.c4_scores(x + d))
        grad, = torch.autograd.grad(gm.sum(), d)
        with torch.no_grad():
            gn = grad.flatten(1).norm(dim=1).clamp_min(1e-30)[:, None, None, None]
            d = _proj(d - (r / 5.0) * grad / gn, r)
            p1, s1 = prob(model, x + d, name, th)
            s_tie = torch.maximum(s_tie, (p1 - p0).abs() / r)
            gmin = torch.minimum(gmin, mafw.margin(s1))
    reached = (gmin <= 1e-3 * g0.clamp_min(1e-30)).float()
    # PGD on |p(x+delta) - p(x)|
    d = torch.randn(x.shape, generator=g, device=x.device)
    d = d / d.flatten(1).norm(dim=1)[:, None, None, None] * (r / 2)
    s_pgd = torch.zeros(B, device=x.device)
    for _ in range(n_pgd):
        d.requires_grad_(True)
        p1, _ = prob(model, x + d, name, th)
        obj = (p1 - p0).abs().sum()
        grad, = torch.autograd.grad(obj, d)
        with torch.no_grad():
            s_pgd = torch.maximum(s_pgd, (p1 - p0).abs() / r)
            gn = grad.flatten(1).norm(dim=1).clamp_min(1e-30)[:, None, None, None]
            d = _proj(d + (r / 4.0) * grad / gn, r)
    with torch.no_grad():
        p1, _ = prob(model, x + d, name, th)
        s_pgd = torch.maximum(s_pgd, (p1 - p0).abs() / r)
    return {"random": s_rand.cpu().numpy(), "tie": s_tie.cpu().numpy(),
            "pgd": s_pgd.cpu().numpy(), "tie_reached": reached.cpu().numpy()}


def _stats(a):
    return {"mean": float(a.mean()), "median": float(np.median(a)), "p95": float(np.quantile(a, .95)),
            "p99": float(np.quantile(a, .99)), "max": float(a.max())}


def sensitivity(track="baseline", arm="aug", tag="c1", radii=(0.05, 0.1, 0.3),
                n_each=1000, names=None, seeds=SEEDS, norm="bn"):
    th = stage_c_calibrate.load()
    x, mt = pcam_data.load("test")
    g = mafw.margin(torch.from_numpy(mt["scores"])).numpy()
    q10 = float(np.quantile(g, 0.10))
    rng = np.random.default_rng(123)
    idx_rand = np.sort(rng.choice(x.shape[0], n_each, replace=False))
    low = np.where(g < q10)[0]
    idx_low = np.sort(rng.choice(low, n_each, replace=False))
    names = names or (["hard", "uniform", "softmax", "randalloc@1.35"]
                      + [f"{k}@{b}" for k in ("sparsemax", "smooth") for b in th["budgets"]])
    out_path = os.path.join(OUT, f"{tag}_sensitivity.json")
    out = mafw_load(out_path) or {"q10_margin": q10, "n_each": n_each, "radii": list(radii),
                                  "subset_hash_random": mafw.array_hash(idx_rand),
                                  "subset_hash_low_margin": mafw.array_hash(idx_low), "results": {}}
    for seed in seeds:
        ck, _, _ = paths(track, arm, seed)
        model = SmallCNNv3(width=24, norm=norm).cuda()
        model.load_state_dict(torch.load(ck, map_location="cuda"))
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        for subset, idx in (("random", idx_rand), ("low_margin", idx_low)):
            xs = pcam_data.to_float(torch.from_numpy(np.asarray(x[idx])).cuda())
            for name in names:
                for r in radii:
                    key = f"seed{seed}/{subset}/{name}/r={r}"
                    if key in out["results"]:
                        continue
                    acc = {"random": [], "tie": [], "pgd": [], "tie_reached": []}
                    for a in range(0, xs.shape[0], 250):
                        res = sensitivities(model, xs[a:a + 250], name, th, r, seed=seed)
                        for k in acc:
                            acc[k].append(res[k])
                    acc = {k: np.concatenate(v) for k, v in acc.items()}
                    out["results"][key] = {k: _stats(acc[k]) for k in ("random", "tie", "pgd")}
                    out["results"][key]["tie_reached_frac"] = float(acc["tie_reached"].mean())
                    print(key, {k: round(out["results"][key][k]["p99"], 4)
                                for k in ("random", "tie", "pgd")}, flush=True)
                mafw.dump_json(out, out_path)
    out["git_sha"] = mafw.git_sha()
    mafw.dump_json(out, out_path)


def mafw_load(path):
    import json
    return json.load(open(path)) if os.path.exists(path) else None


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "metrics"
    if cmd == "metrics":
        metrics()
    elif cmd == "sensitivity":
        sensitivity()
