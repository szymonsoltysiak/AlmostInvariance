"""PatchCamelyon orientation canonicalization -- Experiment C (plan §18).

Scientific question
-------------------
When does a discontinuity in the canonical *representation* propagate through
the downstream network, and when is it masked?

Why PCam and why C4
-------------------
A histopathology patch has no canonical up, so the task is genuinely
rotation-symmetric and an orientation canonicalizer must invent an orientation
from image structure.  That is the setting §18 asks for.

The group is taken to be **C4** (quarter turns), not continuous SO(2), because
rotating an image by an arbitrary angle is *not* an exact group action on a
pixel grid: measured, a rotate-then-unrotate round trip at a generic angle
leaves an error of 17-34% of the image standard deviation from interpolation and
corner cropping, while at multiples of 90 degrees it is exactly zero.  A
continuous-rotation study would therefore measure resampling error rather than
canonicalization behaviour.  With C4 the action is an exact pixel permutation,
the invariance defect of an invariant method really is zero, and the discrete
selection among four orientations is a genuine hard canonicalization with a
genuine tear.  Continuous methods are still evaluated, reported against the
measured resampling floor so the floor is never mistaken for a failure.

The masking question, made measurable
-------------------------------------
Two sensitivities are reported for every method under the same perturbation:

* **representation sensitivity** -- change in the canonicalized image;
* **prediction sensitivity** -- change in the network's logit.

If the representation jumps while the prediction does not, the discontinuity is
*masked* by the downstream network.  If both jump, it *propagates*.  The ratio is
the quantity §18 asks about, and it is reported per method and conditioned on
distance to the singular set.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import report
from ..datasets.pcam import load_pcam, pcam_info
from ..methods import (ImageC4Average, ImageC4Boltzmann, ImageC4Hard,
                       ImageFiniteFrame, ImageHardOrientation, ImageIdentity,
                       ImageRelaxedOrientation, ImageRotationAveraging,
                       c4_degeneracy, rot90_batch, rotate_images)
from ..metrics import image_orientation_score, pose_entropy
from ..models import C4InvariantCNN, SmallCNN, count_parameters
from ..reproducibility import RunManifest
from ..stats import (bootstrap_ci, conditioned_bins, loglog_fit,
                     paired_bootstrap_ci, spearman_ci, stratified_spearman,
                     threshold_sweep)


class ImagePipeline(nn.Module):
    """Orientation mechanism composed with a shared CNN."""

    def __init__(self, mode, net, method=None):
        super().__init__()
        self.mode = mode
        self.net = net
        self.method = method
        self.n_group_evals = getattr(net, "n_group_evals", 1)
        if method is not None:
            self.n_group_evals = 1
            d = getattr(method, "__call__", None)

    def canonical(self, x):
        if self.method is None:
            return x
        with torch.no_grad():
            return self.method(x).canonical

    def forward(self, x):
        if self.mode == "augment" and self.training:
            k = torch.randint(0, 4, (x.shape[0],), device=x.device)
            x = rot90_batch(x, k)
        elif self.method is not None:
            x = self.method(x).canonical
        return self.net(x)


def _train(pipe, x, y, device, steps, batch, lr, seed, log_every=200):
    opt = torch.optim.Adam(pipe.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    pipe.train()
    t0, losses = time.perf_counter(), []
    n = x.shape[0]
    for step in range(steps):
        idx = rng.integers(0, n, batch)
        xb = x[idx].to(device)
        yb = y[idx].to(device)
        loss = F.cross_entropy(pipe(xb), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pipe.parameters(), 5.0)
        opt.step()
        losses.append(float(loss))
        if log_every and (step + 1) % log_every == 0:
            print(f"    step {step+1}/{steps} loss {np.mean(losses[-50:]):.4f}",
                  flush=True)
    return {"final_loss": float(np.mean(losses[-50:])) if losses else float("nan"),
            "train_seconds": time.perf_counter() - t0}


@torch.no_grad()
def _evaluate(pipe, x, y, device, batch=128):
    pipe.eval()
    probs, preds = [], []
    for s in range(0, x.shape[0], batch):
        logit = pipe(x[s:s + batch].to(device))
        p = torch.softmax(logit, dim=-1)[:, 1]
        probs.append(p.cpu())
        preds.append(logit.argmax(-1).cpu())
    p = torch.cat(probs).numpy()
    pr = torch.cat(preds).numpy()
    yy = y.numpy()
    acc = float((pr == yy).mean())
    # AUROC by rank statistic (no sklearn dependency in the hot path)
    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, p.size + 1)
    npos, nneg = int((yy == 1).sum()), int((yy == 0).sum())
    auroc = (float((ranks[yy == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))
             if npos and nneg else float("nan"))
    return {"accuracy": acc, "auroc": auroc, "prob": p, "pred": pr}


@torch.no_grad()
def _c4_consistency(pipe, x, device, batch=128):
    """Prediction agreement across the four exact quarter turns.

    Exact because the action is a pixel permutation, so a disagreement here is a
    real failure of invariance and not a resampling artefact.
    """
    pipe.eval()
    agree, flip = [], []
    for s in range(0, x.shape[0], batch):
        xb = x[s:s + batch].to(device)
        ps = torch.stack([torch.softmax(pipe(torch.rot90(xb, q, dims=(-2, -1))),
                                        dim=-1)[:, 1] for q in range(4)], dim=0)
        lab = (ps > 0.5).float()
        agree.append((lab.std(dim=0) == 0).float().cpu())
        flip.append((ps.max(dim=0).values - ps.min(dim=0).values).cpu())
    return {"consistency": torch.cat(agree).numpy(),
            "prob_range": torch.cat(flip).numpy()}


@torch.no_grad()
def _sensitivities(pipe, x, device, radius, restarts, seed, batch=64):
    """Representation vs prediction sensitivity under the SAME perturbation.

    This is the §18 masking measurement: if the canonical image jumps while the
    logit does not, the downstream network has absorbed the discontinuity.
    """
    pipe.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    rep, pred = [], []
    for s in range(0, x.shape[0], batch):
        xb = x[s:s + batch].to(device)
        B = xb.shape[0]
        c0 = pipe.canonical(xb)
        p0 = torch.softmax(pipe(xb), dim=-1)[:, 1]
        wr = torch.zeros(B, device=device)
        wp = torch.zeros(B, device=device)
        for _ in range(restarts):
            d = torch.randn(xb.shape, device=device, generator=gen)
            flat = d.reshape(B, -1)
            d = (flat / (flat.norm(dim=1, keepdim=True) + 1e-12)
                 * radius).reshape_as(xb)
            c1 = pipe.canonical(xb + d)
            p1 = torch.softmax(pipe(xb + d), dim=-1)[:, 1]
            wr = torch.maximum(wr, (c1 - c0).reshape(B, -1).norm(dim=1) / radius)
            wp = torch.maximum(wp, (p1 - p0).abs() / radius)
        rep.append(wr.cpu())
        pred.append(wp.cpu())
    return {"representation": torch.cat(rep).numpy(),
            "prediction": torch.cat(pred).numpy()}


def resampling_floor(x, device, angles=(0.1, 0.4, 0.8), batch=64):
    """Measured round-trip error of continuous rotation (the confound).

    Reported so that no continuous-rotation invariance number is mistaken for a
    canonicalization failure.  Exact quarter turns are included to show the
    floor really is zero there.
    """
    out = {}
    xb = x[:min(x.shape[0], batch)].to(device)
    for a in angles:
        t = torch.full((xb.shape[0],), float(a), device=device)
        rt = rotate_images(rotate_images(xb, t), -t)
        out[f"angle={a}"] = float((rt - xb).abs().mean())
    k = torch.ones(xb.shape[0], dtype=torch.long, device=device)
    out["quarter_turn_exact"] = float(
        (rot90_batch(rot90_batch(xb, k), -k) - xb).abs().mean())
    out["image_std"] = float(xb.std())
    return out


def run(*, seed=0, device=None, out_root="runs", quick=False,
        final=False, allow_dirty=False,
        n_train=40000, n_test=12000, steps=2000, batch=64, lr=3e-4,
        width=24, n_blocks=4, radius=1.0, restarts=8, methods=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if quick:
        n_train, n_test, steps, restarts = 2000, 800, 60, 2
    cfg = dict(experiment="pcam", seed=seed, device=device, dataset="PatchCamelyon",
               dataset_source="Zenodo record 2546921", n_train=n_train,
               n_test=n_test, steps=steps, batch=batch, lr=lr, width=width,
               n_blocks=n_blocks, sensitivity_radius=radius, restarts=restarts,
               group=("C4 (exact pixel permutation). Continuous SO(2) is also "
                      "evaluated but its invariance is resampling-limited: a "
                      "round trip at a generic angle loses 17-34% of the image "
                      "std, versus exactly 0 at quarter turns."),
               backbone="SmallCNN without global spatial pooling (rotation-SENSITIVE)")
    man = RunManifest("pcam", cfg, seed, root=out_root, final=final, allow_dirty=allow_dirty)
    fig_dir = os.path.dirname(man.path("figures", ".keep"))
    man.write()

    xtr, ytr = load_pcam("train", max_examples=n_train, seed=seed)
    xte, yte = load_pcam("test", max_examples=n_test, seed=seed)
    print(f"[pcam] {xtr.shape[0]} train / {xte.shape[0]} test patches "
          f"(positive fraction {float(ytr.float().mean()):.3f} / "
          f"{float(yte.float().mean()):.3f})", flush=True)

    s_coh = image_orientation_score(xte).numpy()          # continuous coherence
    s_c4 = c4_degeneracy(xte).numpy()                     # C4 score gap
    floor = resampling_floor(xte, device)
    print(f"[pcam] resampling floor: {floor}", flush=True)

    def build(name):
        if name == "c4-equivariant":
            return ImagePipeline("plain", C4InvariantCNN(
                width=width, n_blocks=n_blocks).to(device))
        net = SmallCNN(width=width, n_blocks=n_blocks).to(device)
        if name == "no-canon":
            return ImagePipeline("plain", net)
        if name == "augment-c4":
            return ImagePipeline("augment", net)
        if name == "c4-hard":
            return ImagePipeline("canon", net, ImageC4Hard())
        if name == "c4-average":
            return ImagePipeline("canon", net, ImageC4Average())
        if name.startswith("c4-boltzmann"):
            return ImagePipeline("canon", net, ImageC4Boltzmann(
                eps=float(name.split("=")[-1])))
        if name == "cont-hard-orientation":
            return ImagePipeline("canon", net, ImageHardOrientation())
        if name.startswith("cont-relaxed"):
            return ImagePipeline("canon", net, ImageRelaxedOrientation(
                t=float(name.split("=")[-1])))
        if name.startswith("cont-finite"):
            return ImagePipeline("canon", net, ImageFiniteFrame(
                k=int(name.split("=")[-1])))
        if name.startswith("cont-rot-average"):
            return ImagePipeline("canon", net, ImageRotationAveraging(
                k=int(name.split("=")[-1])))
        raise ValueError(name)

    names = methods or [
        "no-canon", "augment-c4", "c4-hard", "c4-boltzmann=0.05",
        "c4-boltzmann=0.5", "c4-average", "c4-equivariant",
        "cont-hard-orientation", "cont-relaxed=0.1", "cont-rot-average=8"]
    if quick:
        names = ["no-canon", "c4-hard", "c4-equivariant"]

    results, probs = {}, {}
    for name in names:
        print(f"  [{name}] training ...", flush=True)
        try:
            pipe = build(name)
        except Exception as e:
            results[name] = {"error": f"build failed: {e!r}"}
            print(f"    build failed: {e!r}", flush=True)
            continue
        try:
            tr = _train(pipe, xtr, ytr, device, steps, batch, lr, seed)
            ev = _evaluate(pipe, xte, yte, device)
            cons = _c4_consistency(pipe, xte, device)
            sens = _sensitivities(pipe, xte, device, radius, restarts, seed)
        except Exception as e:
            results[name] = {"error": f"run failed: {e!r}"}
            print(f"    run failed: {e!r}", flush=True)
            continue
        rep, prd = sens["representation"], sens["prediction"]
        # masking ratio: representation change per unit prediction change
        near = s_c4 < np.quantile(s_c4, 0.1)
        far = s_c4 > np.quantile(s_c4, 0.9)
        entry = {
            "n_parameters": count_parameters(pipe),
            "n_group_evals": pipe.n_group_evals, **tr,
            "accuracy": ev["accuracy"], "auroc": ev["auroc"],
            "accuracy_ci": bootstrap_ci((ev["pred"] == yte.numpy()).astype(float),
                                        n_boot=500, seed=seed),
            "c4_consistency": float(cons["consistency"].mean()),
            "c4_prob_range_p95": float(np.quantile(cons["prob_range"], 0.95)),
            "representation_sensitivity": {
                "median": float(np.median(rep)), "p95": float(np.quantile(rep, 0.95)),
                "p99": float(np.quantile(rep, 0.99)), "max": float(rep.max())},
            "prediction_sensitivity": {
                "median": float(np.median(prd)), "p95": float(np.quantile(prd, 0.95)),
                "p99": float(np.quantile(prd, 0.99)), "max": float(prd.max())},
            # The §18 masking question.
            #
            # The raw ratio of an image-space norm to a probability difference is
            # not scale-free, so it cannot be read as an absolute quantity.  The
            # interpretable statistic is whether the two sensitivities CO-VARY
            # across patches: if a patch whose canonical representation is
            # unusually sensitive also has an unusually sensitive prediction, the
            # discontinuity propagates; if they are uncorrelated, the downstream
            # network has absorbed it.  The ratio is kept only as a descriptive
            # scale, computed on values normalised by their own medians.
            "masking": {
                "spearman(rep_sens, pred_sens)": spearman_ci(rep, prd, n_boot=300,
                                                             seed=seed),
                "normalised_ratio_median": float(np.median(
                    (rep / max(np.median(rep), 1e-12))
                    / np.maximum(prd / max(np.median(prd), 1e-12), 1e-9))),
                "interpretation": (
                    "high Spearman = the representation discontinuity PROPAGATES "
                    "to the prediction; near-zero = the network MASKS it. The "
                    "raw cross-unit ratio is not scale-free and is not "
                    "interpreted as an absolute number."),
            },
            "near_far_c4_gap": {
                "accuracy_near": float((ev["pred"] == yte.numpy())[near].mean()),
                "accuracy_far": float((ev["pred"] == yte.numpy())[far].mean()),
                "consistency_near": float(cons["consistency"][near].mean()),
                "consistency_far": float(cons["consistency"][far].mean()),
                "rep_sens_near": float(np.median(rep[near])),
                "rep_sens_far": float(np.median(rep[far])),
                "pred_sens_near": float(np.median(prd[near])),
                "pred_sens_far": float(np.median(prd[far])),
            },
            "spearman(rep_sens, 1/c4_gap)": spearman_ci(
                1.0 / (s_c4 + 1e-6), rep, n_boot=300, seed=seed),
            "spearman(pred_sens, 1/c4_gap)": spearman_ci(
                1.0 / (s_c4 + 1e-6), prd, n_boot=300, seed=seed),
            "bins_rep_vs_c4gap": conditioned_bins(s_c4, rep, n_bins=8, mode="log"),
            "bins_pred_vs_c4gap": conditioned_bins(s_c4, prd, n_bins=8, mode="log"),
        }
        results[name] = entry
        probs[name] = ev["pred"]
        print(f"    acc {entry['accuracy']:.4f} auroc {entry['auroc']:.4f} "
              f"C4-consistency {entry['c4_consistency']:.4f} | "
              f"rep p95 {entry['representation_sensitivity']['p95']:.3g} "
              f"pred p95 {entry['prediction_sensitivity']['p95']:.3g}", flush=True)

    ok = {k: v for k, v in results.items() if "error" not in v}
    paired = {}
    if "c4-hard" in probs:
        base = (probs["c4-hard"] == yte.numpy()).astype(float)
        for k, pr in probs.items():
            if k == "c4-hard":
                continue
            paired[f"{k} - c4-hard"] = paired_bootstrap_ci(
                (pr == yte.numpy()).astype(float), base, n_boot=600, seed=seed)

    man.save_json({"data": {"n_train": int(xtr.shape[0]),
                            "n_test": int(xte.shape[0]),
                            "pcam_files": pcam_info()},
                   "resampling_floor": floor,
                   "degeneracy": {
                       "c4_gap_threshold_sweep": threshold_sweep(s_c4),
                       "coherence_threshold_sweep": threshold_sweep(s_coh),
                       "c4_gap_median": float(np.median(s_c4)),
                       "coherence_median": float(np.median(s_coh))},
                   "methods": results, "paired_vs_c4_hard": paired},
                  "pcam.json")
    np.savez_compressed(man.path("per_example", "pcam_scores.npz"),
                        c4_gap=s_c4, coherence=s_coh, label=yte.numpy())

    # --- figures --------------------------------------------------------
    for name, e in ok.items():
        report.plot_failure_modes(
            {f"{name}: representation sensitivity": e["bins_rep_vs_c4gap"],
             f"{name}: prediction sensitivity": e["bins_pred_vs_c4gap"]},
            os.path.join(fig_dir, f"pcam_{name.replace('=','_')}.png"),
            title=f"{name}: does the discontinuity propagate to the prediction?")
    report.plot_cdf({"C4 score gap": s_c4, "structure-tensor coherence": s_coh},
                    os.path.join(fig_dir, "pcam_degeneracy_cdf.png"),
                    xlabel="degeneracy score",
                    title="PCam: near-singular mass for orientation canonicalization")

    # --- report ---------------------------------------------------------
    rows = ["| method | acc | AUROC | C4 consistency | rep sens p95 | "
            "pred sens p95 | $\\rho$(rep,pred) | $\\rho$(rep,1/gap) | "
            "$\\rho$(pred,1/gap) | evals |", "|---" * 10 + "|"]
    for k, v in ok.items():
        rows.append(
            f"| {k} | {v['accuracy']:.4f} | {v['auroc']:.4f} | "
            f"{v['c4_consistency']:.4f} | "
            f"{v['representation_sensitivity']['p95']:.4g} | "
            f"{v['prediction_sensitivity']['p95']:.4g} | "
            f"{v['masking']['spearman(rep_sens, pred_sens)']['spearman']:+.3f} | "
            f"{v['spearman(rep_sens, 1/c4_gap)']['spearman']:+.3f} | "
            f"{v['spearman(pred_sens, 1/c4_gap)']['spearman']:+.3f} | "
            f"{v['n_group_evals']} |")
    nf = ["| method | acc near | acc far | consist. near | consist. far | "
          "rep sens near | rep sens far | pred sens near | pred sens far |",
          "|---" * 9 + "|"]
    for k, v in ok.items():
        g = v["near_far_c4_gap"]
        nf.append(f"| {k} | {g['accuracy_near']:.4f} | {g['accuracy_far']:.4f} | "
                  f"{g['consistency_near']:.4f} | {g['consistency_far']:.4f} | "
                  f"{g['rep_sens_near']:.4g} | {g['rep_sens_far']:.4g} | "
                  f"{g['pred_sens_near']:.4g} | {g['pred_sens_far']:.4g} |")
    pr = ["| comparison | accuracy difference | CI95 | bootstrap p |",
          "|---|---|---|---|"]
    for k, v in paired.items():
        pr.append(f"| {k} | {v['diff']:+.4f} | "
                  f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | "
                  f"{v['p_bootstrap']:.3f} |")
    failed = {k: v["error"] for k, v in results.items() if "error" in v}

    body = (
        f"{int(xtr.shape[0]):,} train / {int(xte.shape[0]):,} test PCam patches, "
        f"{steps} steps, shared rotation-sensitive CNN "
        f"({count_parameters(SmallCNN(width=width, n_blocks=n_blocks)):,} "
        f"parameters).\n\n"
        "**Why C4 and not continuous rotation.** Rotating an image by a generic "
        "angle is not an exact group action on a pixel grid. Measured here, a "
        "rotate-then-unrotate round trip leaves "
        f"{floor.get('angle=0.4', float('nan')):.4f} mean absolute error at 0.4 "
        f"rad against an image standard deviation of {floor['image_std']:.4f} "
        f"(~{100*floor.get('angle=0.4', 0)/max(floor['image_std'],1e-9):.0f}%), "
        f"versus exactly {floor['quarter_turn_exact']:.1e} at a quarter turn. A "
        "continuous-rotation study would therefore be dominated by resampling "
        "rather than by canonicalization, so C4 is the primary group and the "
        "continuous methods are reported against this floor.\n\n"
        + "\n".join(rows) +
        "\n\n### Does the discontinuity propagate or get masked? (§18)\n\n"
        "Representation and prediction sensitivity are measured under the "
        "*same* perturbation. The interpretable statistic is "
        "$\\rho$(rep, pred): if patches with an unusually sensitive canonical "
        "representation also have unusually sensitive predictions, the "
        "discontinuity **propagates**; if the two are uncorrelated, the "
        "downstream network **masks** it. A raw ratio of an image-space norm to "
        "a probability difference is not scale-free and is not interpreted as an "
        "absolute number. Comparing $\\rho$(rep, 1/gap) with "
        "$\\rho$(pred, 1/gap) then says whether the localisation itself "
        "survives the network.\n\n"
        "### Near versus far from the C4 singular set\n\n" + "\n".join(nf) +
        ("\n\n### Paired comparisons on identical test patches\n\n"
         + "\n".join(pr) if paired else "") +
        ("\n\n### Methods that failed\n\n" +
         "\n".join(f"* `{k}`: {v}" for k, v in failed.items()) if failed else ""))
    report.write_markdown(man.path("REPORT.md"),
                          "Experiment C - PatchCamelyon orientation canonicalization",
                          [("Results", body)])
    man.write()
    print(f"[pcam] wrote {man.dir}")
    print("\n".join(rows))
    return man.dir
