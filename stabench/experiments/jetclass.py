"""JetClass permutation canonicalization -- Experiment D (plan §19).

Scientific question
-------------------
On a large real unordered-set dataset, what happens to a sorting-based
canonicalizer as the sorting key approaches a tie?

Setting
-------
A jet is a genuinely unordered set of particles, so the nuisance group is
``S_n`` and the natural hard canonicalizer is to sort by a scalar key -- here
``pt``, the standard choice in jet physics.  That selector is discontinuous
exactly on the tie set, and the plan's degeneracy score is the normalised
minimum adjacent gap

    Delta(X) = min_i |s_(i) - s_(i+1)| / scale(X).

Soft sorting is the canonical relaxation, and §19 asks specifically for its
behaviour as a function of ``Delta / tau`` rather than of either alone: the
sensitivity of a temperature-``tau`` relaxation near a gap ``Delta`` depends on
the ratio, so a one-parameter story in ``tau`` would be misleading.  That
two-parameter collapse is measured here on real jets.

As elsewhere, the downstream backbone is deliberately permutation-**sensitive**
(:class:`~stabench.models.SetOrderSensitiveMLP`); DeepSets and a set transformer
appear as the exactly-invariant architectural alternatives (§2H).
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import report
from ..datasets.jetclass import jetclass_info, load_jets
from ..groups import Permutation
from ..methods import HardSorting, SoftSort
from ..metrics import robust_object_sensitivity, sorting_gap_normalized
from ..models import (DeepSets, SetOrderSensitiveMLP, SetTransformer,
                      count_parameters)
from ..reproducibility import RunManifest
from ..stats import (bootstrap_ci, conditioned_bins, loglog_fit,
                     paired_bootstrap_ci, spearman_ci, stratified_spearman,
                     threshold_sweep)

TAUS = (0.001, 0.01, 0.05, 0.2, 1.0)


class SetPipeline(nn.Module):
    """Ordering mechanism composed with a shared set encoder."""

    def __init__(self, mode, net, method=None, group=None):
        super().__init__()
        self.mode = mode
        self.net = net
        self.method = method
        self.group = group
        self.n_group_evals = 1

    def canonical(self, x):
        if self.method is None:
            return x
        out = self.method(x)
        return out.canonical

    def forward(self, x):
        if self.mode == "augment" and self.training:
            idx = torch.argsort(torch.rand(x.shape[:2], device=x.device), dim=1)
            x = torch.gather(x, 1, idx.unsqueeze(-1).expand_as(x))
        elif self.method is not None:
            x = self.method(x).canonical
        return self.net(x)


def _train(pipe, x, y, device, steps, batch, lr, seed, log_every=250):
    opt = torch.optim.Adam(pipe.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    pipe.train()
    t0, losses = time.perf_counter(), []
    for step in range(steps):
        idx = rng.integers(0, x.shape[0], batch)
        loss = F.cross_entropy(pipe(x[idx].to(device)), y[idx].to(device))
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
def _evaluate(pipe, x, y, device, batch=512):
    pipe.eval()
    pred, prob = [], []
    for s in range(0, x.shape[0], batch):
        lg = pipe(x[s:s + batch].to(device))
        pred.append(lg.argmax(-1).cpu())
        prob.append(torch.softmax(lg, -1)[:, 1].cpu())
    pr, pb = torch.cat(pred).numpy(), torch.cat(prob).numpy()
    yy = y.numpy()
    order = np.argsort(pb)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, pb.size + 1)
    npos, nneg = int((yy == 1).sum()), int((yy == 0).sum())
    auroc = (float((ranks[yy == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))
             if npos and nneg else float("nan"))
    return {"accuracy": float((pr == yy).mean()), "auroc": auroc, "pred": pr}


@torch.no_grad()
def _permutation_consistency(pipe, x, device, n_perm=8, batch=512, seed=0):
    """Prediction agreement across random relabelings -- exact, since permuting a
    set is an exact group action (no resampling floor as in the image case)."""
    pipe.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    agree = []
    for s in range(0, x.shape[0], batch):
        xb = x[s:s + batch].to(device)
        ps = []
        for _ in range(n_perm):
            idx = torch.argsort(torch.rand(xb.shape[:2], device=device,
                                           generator=gen), dim=1)
            xp = torch.gather(xb, 1, idx.unsqueeze(-1).expand_as(xb))
            ps.append(torch.softmax(pipe(xp), -1)[:, 1])
        P = torch.stack(ps, 0)
        agree.append(((P > 0.5).float().std(dim=0) == 0).float().cpu())
    return torch.cat(agree).numpy()


@torch.no_grad()
def _sensitivities(pipe, x, device, radius, restarts, seed, batch=256):
    """Representation and prediction sensitivity under the same perturbation."""
    pipe.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    rep, prd = [], []
    for s in range(0, x.shape[0], batch):
        xb = x[s:s + batch].to(device)
        B = xb.shape[0]
        c0 = pipe.canonical(xb)
        p0 = torch.softmax(pipe(xb), -1)[:, 1]
        wr = torch.zeros(B, device=device)
        wp = torch.zeros(B, device=device)
        for _ in range(restarts):
            d = torch.randn(xb.shape, device=device, generator=gen)
            fl = d.reshape(B, -1)
            d = (fl / (fl.norm(dim=1, keepdim=True) + 1e-12) * radius).reshape_as(xb)
            wr = torch.maximum(wr, (pipe.canonical(xb + d) - c0)
                               .reshape(B, -1).norm(dim=1) / radius)
            wp = torch.maximum(wp, (torch.softmax(pipe(xb + d), -1)[:, 1] - p0)
                               .abs() / radius)
        rep.append(wr.cpu())
        prd.append(wp.cpu())
    return torch.cat(rep).numpy(), torch.cat(prd).numpy()


def run(*, seed=0, device=None, out_root="runs", quick=False,
        final=False, allow_dirty=False,
        n_jets=40000, n_particles=32, steps=1500, batch=128, lr=1e-3,
        radius=0.05, restarts=8, taus=TAUS, methods=None, max_files=4):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if quick:
        n_jets, steps, restarts, max_files = 3000, 60, 2, 10
        taus = (0.01, 0.2)
    cfg = dict(experiment="jetclass", seed=seed, device=device,
               dataset="JetClass", dataset_source="Zenodo record 6619768 (val_5M)",
               n_jets=n_jets, n_particles=n_particles, steps=steps, batch=batch,
               lr=lr, sensitivity_radius=radius, restarts=restarts,
               taus=list(taus), group=f"S_{n_particles}",
               degeneracy="normalised minimum adjacent pt gap (tie set)",
               backbone="SetOrderSensitiveMLP (permutation-SENSITIVE by design)")
    man = RunManifest("jetclass", cfg, seed, root=out_root, final=final, allow_dirty=allow_dirty)
    fig_dir = os.path.dirname(man.path("figures", ".keep"))
    man.write()

    x, scores, y, meta = load_jets(n_jets=n_jets, n_particles=n_particles,
                                   seed=seed, max_files=max_files)
    n = x.shape[0]
    ntr = int(0.7 * n)
    xtr, ytr = x[:ntr], y[:ntr]
    xte, yte = x[ntr:], y[ntr:]
    ste = scores[ntr:]
    gap = sorting_gap_normalized(ste).numpy()
    n_true = meta["n_particles_true"][ntr:].numpy()
    print(f"[jetclass] {n} jets ({ntr} train / {n - ntr} test), "
          f"{n_particles} particles kept, positive fraction "
          f"{float(y.float().mean()):.3f}; median true particle count "
          f"{np.median(meta['n_particles_true'].numpy()):.0f}", flush=True)
    print(f"[jetclass] tie gap: median {np.median(gap):.5f}, "
          f"P(<1e-3) {float((gap < 1e-3).mean()):.4f}", flush=True)

    group = Permutation(n_particles)

    def build(name):
        if name == "deepsets":
            return SetPipeline("plain", DeepSets(hidden=128).to(device))
        if name == "set-transformer":
            return SetPipeline("plain", SetTransformer(d_model=64,
                                                       n_layers=2).to(device))
        net = SetOrderSensitiveMLP(n_items=n_particles, hidden=128).to(device)
        if name == "no-canon":
            return SetPipeline("plain", net)
        if name == "augment-perm":
            return SetPipeline("augment", net)
        if name == "hard-sort":
            return SetPipeline("canon", net,
                               HardSorting(group, score_fn=lambda z: z[..., 0]),
                               group)
        if name.startswith("soft-sort"):
            t = float(name.split("=")[-1])
            return SetPipeline("canon", net,
                               SoftSort(tau=t, score_fn=lambda z: z[..., 0]),
                               group)
        raise ValueError(name)

    names = methods or (["no-canon", "augment-perm", "hard-sort"]
                        + [f"soft-sort=tau={t}" for t in taus]
                        + ["deepsets", "set-transformer"])
    if quick:
        names = ["no-canon", "hard-sort", "soft-sort=tau=0.01", "deepsets"]

    results, preds = {}, {}
    for name in names:
        print(f"  [{name}] training ...", flush=True)
        try:
            pipe = build(name)
            tr = _train(pipe, xtr, ytr, device, steps, batch, lr, seed)
            ev = _evaluate(pipe, xte, yte, device)
            cons = _permutation_consistency(pipe, xte, device, seed=seed)
            rep, prd = _sensitivities(pipe, xte, device, radius, restarts, seed)
        except Exception as e:
            results[name] = {"error": repr(e)[:300]}
            print(f"    failed: {e!r}", flush=True)
            continue
        near = gap < np.quantile(gap, 0.1)
        far = gap > np.quantile(gap, 0.9)
        tau = (float(name.split("=")[-1]) if name.startswith("soft-sort")
               else None)
        entry = {
            "n_parameters": count_parameters(pipe), **tr, "tau": tau,
            "accuracy": ev["accuracy"], "auroc": ev["auroc"],
            "accuracy_ci": bootstrap_ci((ev["pred"] == yte.numpy()).astype(float),
                                        n_boot=500, seed=seed),
            "permutation_consistency": float(cons.mean()),
            "representation_sensitivity": {
                "median": float(np.median(rep)), "p95": float(np.quantile(rep, 0.95)),
                "p99": float(np.quantile(rep, 0.99)), "max": float(rep.max())},
            "prediction_sensitivity": {
                "median": float(np.median(prd)), "p95": float(np.quantile(prd, 0.95)),
                "p99": float(np.quantile(prd, 0.99)), "max": float(prd.max())},
            "spearman(rep, 1/gap)": spearman_ci(1.0 / (gap + 1e-9), rep,
                                                n_boot=300, seed=seed),
            "spearman(pred, 1/gap)": spearman_ci(1.0 / (gap + 1e-9), prd,
                                                 n_boot=300, seed=seed),
            "spearman(rep, pred)": spearman_ci(rep, prd, n_boot=300, seed=seed),
            "bins_rep_vs_gap": conditioned_bins(gap, rep, n_bins=8, mode="log"),
            "powerlaw_rep_vs_gap": loglog_fit(gap, rep, n_boot=300, seed=seed),
            "near_far": {
                "acc_near": float((ev["pred"] == yte.numpy())[near].mean()),
                "acc_far": float((ev["pred"] == yte.numpy())[far].mean()),
                "rep_near": float(np.median(rep[near])),
                "rep_far": float(np.median(rep[far])),
                "consistency_near": float(cons[near].mean()),
                "consistency_far": float(cons[far].mean())},
            # is the effect just "fewer particles"? (§21)
            "stratified_by_particle_count": stratified_spearman(
                1.0 / (gap + 1e-9), rep, n_true.astype(float), n_strata=4),
        }
        if tau is not None:
            # the §19 two-parameter collapse: sensitivity as a function of Delta/tau
            ratio = gap / tau
            entry["delta_over_tau"] = {
                "spearman(rep, tau/Delta)": spearman_ci(1.0 / (ratio + 1e-9), rep,
                                                        n_boot=300, seed=seed),
                "bins_rep_vs_ratio": conditioned_bins(ratio, rep, n_bins=8,
                                                      mode="log"),
                "median_ratio": float(np.median(ratio))}
        results[name] = entry
        preds[name] = ev["pred"]
        print(f"    acc {entry['accuracy']:.4f} auroc {entry['auroc']:.4f} "
              f"perm-consistency {entry['permutation_consistency']:.4f} | "
              f"rep p95 {entry['representation_sensitivity']['p95']:.4g} "
              f"rho(rep,1/gap) "
              f"{entry['spearman(rep, 1/gap)']['spearman']:+.3f}", flush=True)

    ok = {k: v for k, v in results.items() if "error" not in v}
    paired = {}
    if "hard-sort" in preds:
        base = (preds["hard-sort"] == yte.numpy()).astype(float)
        for k, pr in preds.items():
            if k != "hard-sort":
                paired[f"{k} - hard-sort"] = paired_bootstrap_ci(
                    (pr == yte.numpy()).astype(float), base, n_boot=600, seed=seed)

    man.save_json({"data": {"n_jets": n, "n_train": ntr, "n_test": n - ntr,
                            "n_particles": n_particles,
                            "jetclass_files": jetclass_info(),
                            "median_true_particle_count":
                                float(np.median(meta["n_particles_true"].numpy()))},
                   "degeneracy": {"gap_threshold_sweep": threshold_sweep(
                       gap, (1e-5, 1e-4, 1e-3, 1e-2, 0.1)),
                       "gap_median": float(np.median(gap))},
                   "methods": results, "paired_vs_hard_sort": paired}, "jetclass.json")
    np.savez_compressed(man.path("per_example", "jetclass_scores.npz"),
                        gap=gap, n_particles_true=n_true, label=yte.numpy())

    # --- figures --------------------------------------------------------
    soft = {k: v for k, v in ok.items() if v.get("tau") is not None}
    if soft:
        report.plot_failure_modes(
            {f"tau={v['tau']}": v["delta_over_tau"]["bins_rep_vs_ratio"]
             for k, v in soft.items()},
            os.path.join(fig_dir, "jetclass_delta_over_tau.png"),
            title="Soft sorting: sensitivity vs $\\Delta/\\tau$ (the collapse §19 asks for)")
    if ok:
        report.plot_failure_modes(
            {k: v["bins_rep_vs_gap"] for k, v in ok.items()},
            os.path.join(fig_dir, "jetclass_rep_vs_gap.png"),
            title="Representation sensitivity as the tie gap $\\Delta \\to 0$")

    rows = ["| method | $\\tau$ | acc | AUROC | perm consistency | rep p95 | "
            "pred p95 | $\\rho$(rep,$1/\\Delta$) | $\\rho$(pred,$1/\\Delta$) | "
            "$\\rho$(rep,pred) |", "|---" * 10 + "|"]
    for k, v in ok.items():
        rows.append(
            f"| {k} | {v['tau'] if v['tau'] is not None else '-'} | "
            f"{v['accuracy']:.4f} | {v['auroc']:.4f} | "
            f"{v['permutation_consistency']:.4f} | "
            f"{v['representation_sensitivity']['p95']:.4g} | "
            f"{v['prediction_sensitivity']['p95']:.4g} | "
            f"{v['spearman(rep, 1/gap)']['spearman']:+.3f} | "
            f"{v['spearman(pred, 1/gap)']['spearman']:+.3f} | "
            f"{v['spearman(rep, pred)']['spearman']:+.3f} |")
    tr_rows = ["| $\\tau$ | median $\\Delta/\\tau$ | rep p95 | "
               "$\\rho$(rep, $\\tau/\\Delta$) |", "|---|---|---|---|"]
    for k, v in soft.items():
        dt = v["delta_over_tau"]
        tr_rows.append(f"| {v['tau']} | {dt['median_ratio']:.4g} | "
                       f"{v['representation_sensitivity']['p95']:.4g} | "
                       f"{dt['spearman(rep, tau/Delta)']['spearman']:+.3f} |")
    pr = ["| comparison | accuracy difference | CI95 | bootstrap p |",
          "|---|---|---|---|"]
    for k, v in paired.items():
        pr.append(f"| {k} | {v['diff']:+.4f} | [{v['ci95'][0]:+.4f}, "
                  f"{v['ci95'][1]:+.4f}] | {v['p_bootstrap']:.3f} |")
    failed = {k: v["error"] for k, v in results.items() if "error" in v}

    body = (
        f"{n:,} jets ({ntr:,} train / {n-ntr:,} test) from the JetClass "
        f"validation set, top-{n_particles} particles by $p_T$ (median true "
        f"particle count "
        f"{np.median(meta['n_particles_true'].numpy()):.0f}). Shared "
        f"permutation-**sensitive** backbone; DeepSets and the set transformer "
        f"are the exactly-invariant alternatives.\n\n"
        f"Tie gap $\\Delta$: median {np.median(gap):.5f}, "
        f"$P(\\Delta<10^{{-3}})$ = {float((gap<1e-3).mean()):.4f}. Permuting a "
        f"set is an **exact** group action, so unlike the image case there is no "
        f"resampling floor and an invariant method's consistency really is 1.\n\n"
        + "\n".join(rows) +
        "\n\n### The $\\Delta/\\tau$ collapse (§19)\n\n"
        "§19 asks for soft-sort behaviour as a function of $\\Delta/\\tau$ rather "
        "than of either alone, because a temperature-$\\tau$ relaxation near a "
        "gap $\\Delta$ depends on the ratio: the same $\\tau$ is effectively hard "
        "far from a tie and effectively uniform close to one. A one-parameter "
        "story in $\\tau$ would therefore be misleading.\n\n" + "\n".join(tr_rows) +
        ("\n\n### Paired comparisons on identical test jets\n\n" + "\n".join(pr)
         if paired else "") +
        ("\n\n### Methods that failed\n\n" +
         "\n".join(f"* `{k}`: {v}" for k, v in failed.items()) if failed else ""))
    report.write_markdown(man.path("REPORT.md"),
                          "Experiment D - JetClass permutation canonicalization",
                          [("Results", body)])
    man.write()
    print(f"[jetclass] wrote {man.dir}")
    print("\n".join(rows))
    return man.dir
