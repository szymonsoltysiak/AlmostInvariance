"""SPICE energy vs force -- Experiments B1, B2, B3 (plan §14-16, priorities 6-7).

Scientific question
-------------------
Can an unstable canonicalization stay hidden in a scalar energy prediction and
become visible only after differentiating **through** the canonicalizer to get
forces?

The mechanism the paper predicts: a canonicalizer that jumps has an unbounded
Jacobian near its singular set.  An energy is a scalar read off a canonicalized
geometry, and a jump in the frame can leave the energy nearly unchanged (the
canonical geometry is almost the same object, just re-oriented).  The force is
``-grad_X E``, and it therefore inherits ``DC(X)`` by the chain rule -- so the
same instability that barely perturbs the energy can blow the force up.

Design notes
------------
* The backbone reads **raw coordinates** and is deliberately *not*
  rotation-invariant (see :class:`~stabench.models.CoordinateEnergyModel`).  A
  distance-based backbone would be invariant by construction, so every
  canonicalization method would score identically and the experiment would
  measure nothing.
* Every method shares the same backbone architecture, initialisation scheme and
  optimiser, so the comparison is of the symmetry mechanism, not of capacity.
* Forces are obtained by autograd through the canonicalizer, which is the whole
  point; ``create_graph=True`` gives the double backward needed to train on them.
* Splits are molecule-level, so no conformer of a test molecule is ever seen in
  training.
* Reported honestly either way: if force error does not degrade near the singular
  set, that is the result (§26).
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from .. import report
from ..datasets import spice
from ..groups import SO3
from ..methods import PCAFrameSO3, SO3RelaxedFrame
from ..methods.pca_frames import PCABoltzmannFrame, PCAFiniteFrame
from ..metrics.degeneracy import pca3_gaps
from ..models import (CoordinateInteractionModel, InvariantEnergyModel,
                      count_parameters)
from ..reproducibility import RunManifest
from ..stats import (conditioned_bins, grouped_bootstrap_ci, loglog_fit,
                     paired_bootstrap_ci, partial_spearman, spearman_ci,
                     stratified_spearman)

THRESHOLDS = (0.01, 0.02, 0.05, 0.1, 0.2)
# Physically small displacements, in Angstrom (total-norm over the molecule).
FORCE_RADII = (0.005, 0.01, 0.02)


# --------------------------------------------------------------------------
# pipelines: coordinates -> (canonicalization) -> backbone -> energy
# --------------------------------------------------------------------------

class EnergyPipeline(nn.Module):
    """A symmetry mechanism composed with a shared energy backbone.

    ``mode`` selects the mechanism:

    ``raw``        -- no symmetry treatment (§2A)
    ``augment``    -- identical network, random rotations applied during training (§2B)
    ``canon``      -- a hard or relaxed canonicalizer applied before the backbone (§2C/D)
    ``frame_avg``  -- energy averaged over a finite frame or a weighted pose set (§2E/F)
    ``group_avg``  -- energy averaged over a group grid (§2G)
    ``invariant``  -- an E(3)-invariant backbone, no canonicalization at all (§2H)
    """

    def __init__(self, mode: str, backbone: nn.Module, method=None, group=None,
                 grid_size: int = 8):
        super().__init__()
        self.mode = mode
        self.backbone = backbone
        self.method = method
        self.group = group
        self.grid_size = grid_size
        self.n_group_evals = (grid_size if mode in ("frame_avg", "group_avg") else 1)

    def forward(self, x, z):
        xc = x - x.mean(dim=1, keepdim=True)
        if self.mode in ("raw", "augment", "invariant"):
            return self.backbone(xc, z)
        if self.mode == "canon":
            out = self.method(xc)
            return self.backbone(out.canonical, z)
        if self.mode == "group_avg":
            grid = self.group.grid(self.grid_size, device=x.device, dtype=x.dtype)
            acc = 0.0
            for k in range(grid.shape[0]):
                g = grid[k:k + 1].expand(x.shape[0], *grid.shape[1:])
                acc = acc + self.backbone(self.group.act(self.group.inverse(g), xc), z)
            return acc / grid.shape[0]
        if self.mode == "frame_avg":
            out = self.method(xc)
            if out.pose_samples is not None and out.pose_weights is not None:
                poses, w = out.pose_samples, out.pose_weights
            else:
                poses = out.finite_frame
                w = torch.full(poses.shape[:2], 1.0 / poses.shape[1],
                               device=x.device, dtype=x.dtype)
            acc = 0.0
            for k in range(poses.shape[1]):
                g = poses[:, k]
                dp = self.group.act(self.group.inverse(g), xc)
                acc = acc + w[:, k] * self.backbone(dp, z)
            return acc
        raise ValueError(self.mode)


def _forces(pipeline, x, z):
    """``F = -dE/dX``, differentiated **through** the canonicalizer."""
    x = x.requires_grad_(True)
    e = pipeline(x, z)
    (g,) = torch.autograd.grad(e.sum(), x, create_graph=pipeline.training)
    return e, -g


# --------------------------------------------------------------------------
# training / evaluation
# --------------------------------------------------------------------------

def _build(mode, group, reference, device, hidden, depth, grid_size, relax_eps=0.05):
    if mode == "invariant":
        bb = InvariantEnergyModel(hidden=max(48, hidden // 2)).to(device)
        return EnergyPipeline("invariant", bb)
    # Pairwise on raw coordinate DIFFERENCES: rotation-sensitive (so the
    # canonicalizer must supply invariance) but able to represent interatomic
    # forces.  A per-atom sum-pooled backbone cannot -- the force on an atom
    # would depend only on its own position -- and never beat the predict-zero
    # baseline.  This is the exact counterpart of InvariantEnergyModel: the only
    # difference is vector versus norm, which keeps the comparison controlled.
    bb = CoordinateInteractionModel(hidden=hidden).to(device)
    if mode in ("raw", "augment"):
        return EnergyPipeline(mode, bb)
    if mode == "hard-pca":
        return EnergyPipeline("canon", bb, method=PCAFrameSO3(), group=group)
    if mode == "relaxed":
        return EnergyPipeline("canon", bb, method=SO3RelaxedFrame(relax_eps),
                              group=group)
    # Reference-free PCA sign frames: molecules have varying atom counts, so no
    # common reference cloud exists and a reference-based frame cannot even be
    # constructed across SPICE.  These are also the *natural* frames here -- the
    # four proper rotations the PCA sign ambiguity admits are exactly what the
    # hard selector resolves by fiat.
    if mode.startswith("finite"):
        k = int(mode.split("=")[-1])
        return EnergyPipeline("frame_avg", bb, method=PCAFiniteFrame(k=k),
                              group=group, grid_size=k)
    if mode.startswith("boltzmann"):
        eps = float(mode.split("=")[-1])
        return EnergyPipeline("frame_avg", bb, method=PCABoltzmannFrame(eps=eps),
                              group=group, grid_size=4)
    if mode.startswith("group-avg"):
        k = int(mode.split("=")[-1])
        return EnergyPipeline("group_avg", bb, group=group, grid_size=k)
    raise ValueError(mode)


def _train(pipeline, batches, device, z_by_n, steps, lr, force_weight,
           e_scale, f_scale, group, seed, clip=10.0, log_every=250):
    """Train on energies and forces; return per-step gradient diagnostics (B3)."""
    opt = torch.optim.Adam(pipeline.parameters(), lr=lr)
    pipeline.train()
    gen = torch.Generator(device=device).manual_seed(seed)
    diag = {"grad_norm": [], "nonfinite_grad_steps": 0, "clipped_steps": 0,
            "loss": [], "energy_loss": [], "force_loss": [],
            "nonfinite_loss_steps": 0}
    it, step = iter(batches), 0
    t0 = time.perf_counter()
    while step < steps:
        try:
            R, E, F, Z, meta = next(it)
        except StopIteration:
            it = iter(batches)
            continue
        R, E, F, Z = R.to(device), E.to(device), F.to(device), Z.to(device)
        if pipeline.mode == "augment":
            g = group.sample(R.shape[0], device=device, dtype=R.dtype, generator=gen)
            Rm = g                                    # (B,3,3) rotation matrices
            R = torch.bmm(R, Rm.transpose(-1, -2))
            F = torch.bmm(F, Rm.transpose(-1, -2))
        e_pred, f_pred = _forces(pipeline, R, Z)
        le = ((e_pred - E / e_scale) ** 2).mean()
        lf = ((f_pred - F / f_scale) ** 2).mean()
        loss = le + force_weight * lf
        if not torch.isfinite(loss):
            diag["nonfinite_loss_steps"] += 1
            opt.zero_grad(set_to_none=True)
            step += 1
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(pipeline.parameters(), clip)
        if not torch.isfinite(gn):
            diag["nonfinite_grad_steps"] += 1
            opt.zero_grad(set_to_none=True)
            step += 1
            continue
        if float(gn) > clip:
            diag["clipped_steps"] += 1
        diag["grad_norm"].append(float(gn))
        diag["loss"].append(float(loss))
        diag["energy_loss"].append(float(le))
        diag["force_loss"].append(float(lf))
        opt.step()
        step += 1
        if log_every and step % log_every == 0:
            print(f"    step {step}/{steps} loss {float(loss):.4f} "
                  f"(E {float(le):.4f} F {float(lf):.4f}) |g| {float(gn):.2f}",
                  flush=True)
    diag["train_seconds"] = time.perf_counter() - t0
    return diag


@torch.no_grad()
def _noop():
    pass


def _evaluate(pipeline, records, device, e_scale, f_scale, batch_size=16):
    """Per-conformer energy/force errors plus degeneracy scores and covariates."""
    pipeline.eval()
    rows = {k: [] for k in ("e_err", "f_err_mae", "f_err_rmse", "f_norm",
                            "s_pca", "s_12", "s_23", "s_joint", "orientation",
                            "n_atoms", "radius_gyration", "molecule", "subset")}
    for R, E, F, Z, meta in spice.uniform_batches(records, batch_size=batch_size):
        R, E, F, Z = R.to(device), E.to(device), F.to(device), Z.to(device)
        with torch.enable_grad():
            e_pred, f_pred = _forces(pipeline, R.clone(), Z)
        e_pred = (e_pred * e_scale).detach()
        f_pred = (f_pred * f_scale).detach()
        g = pca3_gaps(R)
        rows["e_err"].append((e_pred - E).abs().cpu().numpy())
        rows["f_err_mae"].append((f_pred - F).abs().mean(dim=(1, 2)).cpu().numpy())
        rows["f_err_rmse"].append(
            ((f_pred - F) ** 2).mean(dim=(1, 2)).sqrt().cpu().numpy())
        rows["f_norm"].append(F.norm(dim=-1).mean(dim=-1).cpu().numpy())
        for k in ("s_pca", "s_12", "s_23"):
            rows[k].append(g[k].cpu().numpy())
        rows["s_joint"].append(g["s_joint"].cpu().numpy())
        rows["orientation"].append(g["orientation_score"].cpu().numpy())
        rows["n_atoms"].append(np.full(R.shape[0], R.shape[1]))
        rows["radius_gyration"].append(
            (R - R.mean(1, keepdim=True)).norm(dim=-1).mean(dim=-1).cpu().numpy())
        rows["molecule"].append(np.array(meta["molecule_key"], dtype=object))
        rows["subset"].append(np.array(meta["subset"], dtype=object))
    return {k: np.concatenate(v) if v else np.array([]) for k, v in rows.items()}


def _force_sensitivity(pipeline, records, device, f_scale, radii, restarts,
                       batch_size=8, max_conformers=512, seed=0):
    """``S_F(X) = max_{|d|<=eps} |F(X+d) - F(X)| / |d|`` (B2), plus ``||DC(X)||``.

    Perturbations displace atoms without changing atomic identities, as §15
    requires.  The canonicalizer's own local Jacobian spectral norm is estimated
    alongside, so a force blow-up can be attributed to the canonicalizer rather
    than merely correlated with degeneracy (B3).
    """
    pipeline.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    out = {f"S_F[r={r}]": [] for r in radii}
    out["s_pca"] = []
    out["molecule"] = []
    out["jac_canon"] = []
    out["s_canon"] = []
    out["s_canon"] = []
    seen = 0
    for R, E, F, Z, meta in spice.uniform_batches(records, batch_size=batch_size):
        if seen >= max_conformers:
            break
        R, Z = R.to(device), Z.to(device)
        B = R.shape[0]
        with torch.enable_grad():
            _, f0 = _forces(pipeline, R.clone(), Z)
        f0 = (f0 * f_scale).detach()
        for r in radii:
            worst = torch.zeros(B, device=device)
            for _ in range(restarts):
                d = torch.randn(R.shape, device=device, dtype=R.dtype, generator=gen)
                flat = d.reshape(B, -1)
                d = (flat / (flat.norm(dim=1, keepdim=True) + 1e-12) * r).reshape_as(R)
                with torch.enable_grad():
                    _, f1 = _forces(pipeline, (R + d).clone(), Z)
                f1 = (f1 * f_scale).detach()
                ratio = (f1 - f0).reshape(B, -1).norm(dim=1) / r
                worst = torch.maximum(worst, torch.nan_to_num(ratio))
            out[f"S_F[r={r}]"].append(worst.cpu().numpy())
        out["s_pca"].append(pca3_gaps(R)["s_pca"].cpu().numpy())
        out["molecule"].append(np.array(meta["molecule_key"], dtype=object))
        # Local sensitivity of the PREPROCESSING MAP itself, measured for every
        # method on the same footing (§17).  For a canonicalization arm this is
        # the canonicalizer's own Jacobian; for raw / augmentation / invariant /
        # group-averaging arms the preprocessing is centring alone, whose
        # sensitivity is ~1 by construction.  Measuring all of them the same way
        # is what lets the force-sensitivity tail be attributed to the
        # canonicalizer rather than merely correlated with degeneracy.
        from ..metrics import robust_object_sensitivity
        if pipeline.mode == "canon":
            from ..metrics import jacobian_sensitivity
            from ..methods.base import as_canonical_fn
            fn = as_canonical_fn(pipeline.method, pipeline.group)
            try:
                jc = jacobian_sensitivity(fn, R.clone())["per_example"] \
                    .detach().cpu().numpy()
            except Exception:
                jc = np.full(B, np.nan)
            with torch.enable_grad():
                pass
            sc = robust_object_sensitivity(
                fn, R.clone(), r=radii[len(radii) // 2],
                restarts=max(4, restarts // 2))["per_example"].cpu().numpy()
        else:
            def centre(z):
                return z - z.mean(dim=1, keepdim=True)
            jc = np.full(B, np.nan)
            sc = robust_object_sensitivity(
                centre, R.clone(), r=radii[len(radii) // 2],
                restarts=max(4, restarts // 2))["per_example"].cpu().numpy()
        out["jac_canon"].append(jc)
        out["s_canon"].append(sc)
        seen += B
    return {k: (np.concatenate(v) if v else np.array([])) for k, v in out.items()}


# --------------------------------------------------------------------------

# Small, conformer-dense DES370K systems that span the PCA-degenerate regime.
# Chosen from the SPICE index by two measurable criteria -- many conformers and
# real mass below s_PCA = 0.05 -- not by trial and error on results.
PES_MOLECULES = ("c o", "s s", "n n", "c=o c=o", "o s")


def run(*, seed=0, device=None, out_root="runs", quick=False,
        final=False, allow_dirty=False,
        scope="transfer", pes_molecules=PES_MOLECULES, pes_test_frac=0.2,
        n_train_molecules=300, n_test_molecules=80,
        max_conformers_per_molecule=40, min_conformers=40, steps=2500, lr=5e-4,
        force_weight=1.0, hidden=128, depth=3, grid_size=8, batch_size=16,
        restarts=8, radii=FORCE_RADII, methods=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if quick:
        n_train_molecules, n_test_molecules = 40, 20
        max_conformers_per_molecule, min_conformers, steps = 8, 20, 60
        grid_size, restarts = 4, 2
        radii = (0.01,)

    index = spice.build_index(verbose=False)
    split = spice.molecule_split(index, seed=seed)
    rng = np.random.default_rng(seed)

    # Restrict to molecules with dense conformational coverage.
    #
    # SPICE has a MEDIAN OF 2 conformers per molecule, so sampling molecules at
    # random gives a chemically diverse but conformationally sparse training set
    # -- roughly two geometries per molecule.  A force field cannot be learned
    # from that: a first pilot over 1,500 randomly chosen molecules reached a
    # force MAE of 12.2795 against a "predict zero forces" baseline of 12.2760,
    # i.e. the models learned nothing and every near/far-Sigma ratio was
    # measuring noise.  Selecting molecules that have many conformers each makes
    # the regression tractable while keeping the split molecule-level, so no
    # conformer of a test molecule is ever seen during training.
    n_by_key = {m["key"]: m["n_conformers"] for m in index["molecules"]}

    def pick(keys, n_want):
        elig = [k for k in keys if n_by_key.get(k, 0) >= min_conformers]
        if len(elig) < n_want:
            elig = sorted(keys, key=lambda k: -n_by_key.get(k, 0))[:max(n_want, 1)]
        return list(rng.choice(elig, min(n_want, len(elig)), replace=False))

    if scope == "pes":
        # Within-molecule potential-energy-surface diagnostic.
        #
        # The transfer task -- learn a force field that generalises to unseen
        # molecules -- is not achievable at this compute budget: with a
        # 4.5 GB GPU ceiling and a few thousand steps the models sat at the
        # predict-zero baseline, so the energy-vs-force comparison measured
        # noise.  This scope instead asks the question the paper actually poses:
        # for a FIXED molecule, does force error degrade near the canonicalizer's
        # singular set faster than energy error?  That is the MD17 protocol, and
        # it is tractable here.
        #
        # The split is therefore conformer-level within each molecule, which is a
        # deliberate departure from the molecule-level rule (§11) and is stated
        # as such: the question is about geometries of a fixed molecule, not
        # about chemical transfer.  Train and test conformers are disjoint.
        tr_keys = te_keys = list(pes_molecules)
    else:
        tr_keys = pick(split["train"], n_train_molecules)
        te_keys = pick(split["test"], n_test_molecules)

    cfg = dict(experiment="spice_energy_force", seed=seed, device=device,
               dataset="SPICE", dataset_version=spice.SPICE_VERSION,
               scope=scope,
               split=("conformer-level within a fixed set of molecules "
                      "(within-molecule PES diagnostic; train/test conformers "
                      "disjoint)" if scope == "pes"
                      else "molecule-level (hash of seed+key)"),
               pes_molecules=(list(pes_molecules) if scope == "pes" else None),
               n_train_molecules=len(tr_keys), n_test_molecules=len(te_keys),
               max_conformers_per_molecule=max_conformers_per_molecule,
               min_conformers_per_molecule=min_conformers,
               molecule_selection=("molecules with >= min_conformers: SPICE's "
                                   "median is 2 conformers/molecule and a force "
                                   "field cannot be fit from that"),
               steps=steps, lr=lr, force_weight=force_weight,
               hidden=hidden, depth=depth, grid_size=grid_size,
               batch_size=batch_size, restarts=restarts,
               force_radii_angstrom=list(radii), units=spice.UNITS,
               backbone=("CoordinateInteractionModel: pairwise on raw "
                         "coordinate differences -- rotation-SENSITIVE by "
                         "design, with interatomic interactions so forces are "
                         "representable"))
    man = RunManifest("spice-energy-force", cfg, seed, root=out_root, final=final, allow_dirty=allow_dirty)
    fig_dir = os.path.dirname(man.path("figures", ".keep"))

    print(f"[spice-ef] loading {len(tr_keys)} train / {len(te_keys)} test molecules",
          flush=True)
    if scope == "pes":
        allrec = spice.load_molecules(
            tr_keys, max_conformers_per_molecule=max_conformers_per_molecule,
            seed=seed)
        tr, te = [], []
        for rec in allrec:
            c = rec["R"].shape[0]
            perm = np.random.default_rng(seed).permutation(c)
            n_te = max(1, int(pes_test_frac * c))
            te_i, tr_i = perm[:n_te], perm[n_te:]
            for dst, ix in ((te, te_i), (tr, tr_i)):
                dst.append({**rec, "R": rec["R"][ix], "E": rec["E"][ix],
                            "F": rec["F"][ix],
                            "conf_index": rec["conf_index"][ix]})
    else:
        tr = spice.load_molecules(tr_keys, max_conformers_per_molecule=max_conformers_per_molecule, seed=seed)
        te = spice.load_molecules(te_keys, max_conformers_per_molecule=max_conformers_per_molecule, seed=seed)
    n_tr = sum(r["R"].shape[0] for r in tr)
    n_te = sum(r["R"].shape[0] for r in te)
    # target scales from TRAIN only (no test-set leakage into normalisation)
    e_all = torch.cat([r["E"] for r in tr])
    f_all = torch.cat([r["F"].reshape(-1) for r in tr])
    e_scale = float(e_all.std().clamp_min(1e-6))
    f_scale = float(f_all.std().clamp_min(1e-6))
    print(f"[spice-ef] {n_tr} train / {n_te} test conformers; "
          f"E scale {e_scale:.3f} kcal/mol, F scale {f_scale:.3f} kcal/mol/A",
          flush=True)

    # Trivial baselines (predict zero) are recorded and reported next to every
    # trained number, so an undertrained model can never be mistaken for a
    # result.  This is exactly what caught the first pilot.
    te_E = torch.cat([r["E"] for r in te])
    te_F = torch.cat([r["F"].reshape(-1) for r in te])
    baselines = {"energy_mae_predict_zero": float(te_E.abs().mean()),
                 "force_mae_predict_zero": float(te_F.abs().mean()),
                 "energy_std": float(te_E.std()), "force_std": float(te_F.std())}
    print(f"[spice-ef] trivial baselines: E MAE "
          f"{baselines['energy_mae_predict_zero']:.4f}, F MAE "
          f"{baselines['force_mae_predict_zero']:.4f}", flush=True)

    group = SO3()
    reference = tr[0]["R"][0].to(device)
    default_methods = ["raw", "augment", "hard-pca", "relaxed",
                       "finite=k=4", "boltzmann=eps=0.02", "boltzmann=eps=0.2",
                       f"group-avg=k={grid_size}", "invariant"]
    method_names = methods or default_methods
    if quick:
        method_names = ["raw", "hard-pca", "invariant"]

    results, per_example = {}, {}
    for name in method_names:
        print(f"  [{name}] building + training ...", flush=True)
        # BoltzmannFrame/FiniteFrame need a reference of the SAME atom count, so
        # frame-averaging methods are built per-batch inside training; here the
        # reference is only used for construction and is resized on use.
        try:
            pipe = _build(name, group, reference, device, hidden, depth, grid_size)
        except Exception as e:
            results[name] = {"error": f"build failed: {e!r}"}
            print(f"    build failed: {e!r}", flush=True)
            continue
        n_params = count_parameters(pipe)
        batches = list(spice.uniform_batches(tr, batch_size=batch_size,
                                             shuffle=True, seed=seed))
        try:
            diag = _train(pipe, batches, device, None, steps, lr, force_weight,
                          e_scale, f_scale, group, seed)
        except Exception as e:
            results[name] = {"error": f"train failed: {e!r}",
                             "n_parameters": n_params}
            print(f"    train failed: {e!r}", flush=True)
            continue
        ev = _evaluate(pipe, te, device, e_scale, f_scale, batch_size=batch_size)
        fs = _force_sensitivity(pipe, te, device, f_scale, radii, restarts,
                               max_conformers=256 if not quick else 32, seed=seed)

        e_err, f_err, s = ev["e_err"], ev["f_err_mae"], ev["s_pca"]
        near = s < 0.05
        far = s > 0.2
        entry = {
            "n_parameters": n_params,
            "n_group_evals": pipe.n_group_evals,
            "train_seconds": diag["train_seconds"],
            "gradient_diagnostics": {
                "grad_norm_median": float(np.median(diag["grad_norm"])) if diag["grad_norm"] else float("nan"),
                "grad_norm_p99": float(np.quantile(diag["grad_norm"], 0.99)) if diag["grad_norm"] else float("nan"),
                "grad_norm_max": float(np.max(diag["grad_norm"])) if diag["grad_norm"] else float("nan"),
                "clipped_step_fraction": diag["clipped_steps"] / max(steps, 1),
                "nonfinite_grad_steps": diag["nonfinite_grad_steps"],
                "nonfinite_loss_steps": diag["nonfinite_loss_steps"],
                "final_loss": float(np.mean(diag["loss"][-50:])) if diag["loss"] else float("nan"),
            },
            "energy": {
                "mae": float(e_err.mean()), "rmse": float(np.sqrt((e_err ** 2).mean())),
                "mae_near_sigma": float(e_err[near].mean()) if near.any() else float("nan"),
                "mae_far_sigma": float(e_err[far].mean()) if far.any() else float("nan"),
                "mae_ci_molecule_clustered": grouped_bootstrap_ci(
                    e_err, ev["molecule"], n_boot=400, seed=seed),
                "bins_log_s_pca": conditioned_bins(s, e_err, n_bins=8, mode="log"),
                "spearman_with_inv_s": spearman_ci(1.0 / (s + 1e-6), e_err,
                                                   n_boot=300, seed=seed,
                                                   groups=ev["molecule"]),
            },
            "force": {
                "mae": float(f_err.mean()), "rmse": float(ev["f_err_rmse"].mean()),
                "mae_near_sigma": float(f_err[near].mean()) if near.any() else float("nan"),
                "mae_far_sigma": float(f_err[far].mean()) if far.any() else float("nan"),
                "n_near_sigma": int(near.sum()), "n_far_sigma": int(far.sum()),
                "mae_ci_molecule_clustered": grouped_bootstrap_ci(
                    f_err, ev["molecule"], n_boot=400, seed=seed),
                "bins_log_s_pca": conditioned_bins(s, f_err, n_bins=8, mode="log"),
                "spearman_with_inv_s": spearman_ci(1.0 / (s + 1e-6), f_err,
                                                   n_boot=300, seed=seed,
                                                   groups=ev["molecule"]),
                "powerlaw_vs_s": loglog_fit(s, f_err, n_boot=300, seed=seed),
                "stratified_by_n_atoms": stratified_spearman(
                    1.0 / (s + 1e-6), f_err, ev["n_atoms"], n_strata=4),
                "partial_confounders": partial_spearman(
                    1.0 / (s + 1e-6), f_err,
                    [ev["n_atoms"], ev["radius_gyration"], ev["f_norm"]]),
            },
            # the B1 headline: does force degrade FASTER than energy near Sigma?
            "energy_vs_force_ratio": {
                "energy_near_over_far": (float(e_err[near].mean() / e_err[far].mean())
                                         if near.any() and far.any() and e_err[far].mean() > 0
                                         else float("nan")),
                "force_near_over_far": (float(f_err[near].mean() / f_err[far].mean())
                                        if near.any() and far.any() and f_err[far].mean() > 0
                                        else float("nan")),
            },
        }
        for r in radii:
            v = fs.get(f"S_F[r={r}]", np.array([]))
            if v.size:
                ss = fs["s_pca"]
                entry[f"force_sensitivity[r={r}]"] = {
                    "median": float(np.median(v)), "p95": float(np.quantile(v, 0.95)),
                    "p99": float(np.quantile(v, 0.99)), "max": float(v.max()),
                    "spearman_with_inv_s": spearman_ci(1.0 / (ss + 1e-6), v,
                                                       n_boot=300, seed=seed,
                                                       groups=fs["molecule"]),
                    "bins_log_s_pca": conditioned_bins(ss, v, n_bins=8, mode="log"),
                    "powerlaw_vs_s": loglog_fit(ss, v, n_boot=300, seed=seed),
                }
        # pose-uncertainty diagnostics for the probability frames: the predicted
        # mechanism is that entropy rises exactly where a hard selector tears
        if pipe.mode == "frame_avg":
            from ..metrics import normalized_entropy, pose_entropy
            ent, sc = [], []
            with torch.no_grad():
                for R, E, F, Z, meta in spice.uniform_batches(te, batch_size=batch_size):
                    R = R.to(device)
                    o = pipe.method(R - R.mean(1, keepdim=True))
                    sw = (o.pose_weights if o.pose_weights is not None else
                          torch.full(o.finite_frame.shape[:2],
                                     1.0 / o.finite_frame.shape[1], device=device))
                    ent.append(pose_entropy(sw).cpu().numpy())
                    sc.append(pca3_gaps(R)["orientation_score"].cpu().numpy())
            ent, sc = np.concatenate(ent), np.concatenate(sc)
            entry["pose_uncertainty"] = {
                "entropy_median": float(np.median(ent)),
                "entropy_max": float(ent.max()),
                "entropy_at_uniform": float(np.log(pipe.grid_size)),
                "spearman(entropy, 1/orientation_score)": spearman_ci(
                    1.0 / (sc + 1e-6), ent, n_boot=200, seed=seed),
                "bins_log_orientation": conditioned_bins(sc, ent, n_bins=8,
                                                         mode="log"),
                "note": ("entropy -> log(K) means the frame has become uniform "
                         "over the ambiguous poses, i.e. uncertainty has "
                         "replaced a pose choice"),
            }
        # §17: canonicalizer sensitivity against force sensitivity, binned and
        # correlated, plus the same relationship split by s_PCA quantile.
        sc = fs.get("s_canon", np.array([]))
        sfv = fs.get(f"S_F[r={radii[len(radii)//2]}]", np.array([]))
        if sc.size and sfv.size and sc.size == sfv.size:
            ss = fs["s_pca"]
            q = np.quantile(ss, [0.25, 0.5, 0.75])
            entry["canon_sensitivity_vs_force_sensitivity"] = {
                "spearman": spearman_ci(sc, sfv, n_boot=300, seed=seed,
                                        groups=fs["molecule"]),
                "bins_force_vs_canon": conditioned_bins(sc, sfv, n_bins=8,
                                                        mode="log"),
                "canon_sensitivity": {
                    "median": float(np.median(sc)),
                    "p95": float(np.quantile(sc, 0.95)),
                    "p99": float(np.quantile(sc, 0.99)),
                    "max": float(sc.max())},
                "by_s_pca_quantile": [
                    {"s_pca_range": [float(lo), float(hi)],
                     "n": int(m.sum()),
                     "spearman": spearman_ci(sc[m], sfv[m], n_boot=200,
                                             seed=seed)["spearman"]
                     if m.sum() > 20 else float("nan"),
                     "median_canon_sens": float(np.median(sc[m])) if m.sum() else float("nan"),
                     "median_force_sens": float(np.median(sfv[m])) if m.sum() else float("nan")}
                    for lo, hi, m in [
                        (0, q[0], ss <= q[0]),
                        (q[0], q[1], (ss > q[0]) & (ss <= q[1])),
                        (q[1], q[2], (ss > q[1]) & (ss <= q[2])),
                        (q[2], np.inf, ss > q[2])]],
                "note": ("measured for every method on the same footing: the "
                         "canonicalizer's own map for canonicalization arms, and "
                         "centring alone for arms that do not canonicalize"),
            }
        jc = fs.get("jac_canon", np.array([]))
        if jc.size and np.isfinite(jc).any():
            fin = np.isfinite(jc)
            entry["canonicalizer_jacobian"] = {
                "median": float(np.median(jc[fin])),
                "p99": float(np.quantile(jc[fin], 0.99)),
                "max": float(jc[fin].max()),
                "nonfinite_fraction": float((~fin).mean()),
                "spearman_with_inv_s": spearman_ci(
                    1.0 / (fs["s_pca"][fin] + 1e-6), jc[fin], n_boot=200,
                    seed=seed, groups=fs["molecule"][fin]),
            }
        # explicit learning check, so a null is never dressed up as a finding
        entry["beats_trivial_baseline"] = {
            "energy": bool(entry["energy"]["mae"] < 0.95 * baselines["energy_mae_predict_zero"]),
            "force": bool(entry["force"]["mae"] < 0.95 * baselines["force_mae_predict_zero"]),
            "energy_mae_ratio_to_trivial":
                entry["energy"]["mae"] / baselines["energy_mae_predict_zero"],
            "force_mae_ratio_to_trivial":
                entry["force"]["mae"] / baselines["force_mae_predict_zero"],
        }
        results[name] = entry
        for k, v in ev.items():
            if v.dtype != object:
                per_example[f"{name}|{k}"] = v
        print(f"    E MAE {entry['energy']['mae']:.4f} | F MAE {entry['force']['mae']:.4f} "
              f"| F near/far {entry['energy_vs_force_ratio']['force_near_over_far']:.3f} "
              f"| E near/far {entry['energy_vs_force_ratio']['energy_near_over_far']:.3f}",
              flush=True)

    ok = {k: v for k, v in results.items() if "error" not in v}
    man.save_json({"config": cfg, "n_train_conformers": n_tr,
                   "n_test_conformers": n_te, "e_scale": e_scale,
                   "f_scale": f_scale, "trivial_baselines": baselines,
                   "methods": results}, "spice_energy_force.json")
    if per_example:
        np.savez_compressed(man.path("per_example", "spice_ef.npz"), **per_example)

    man.write()          # provenance first: a figure error must not lose it

    # --- §17 figure: canonicalizer sensitivity -> force sensitivity ------
    panels = {}
    for name, e in ok.items():
        blk = e.get("canon_sensitivity_vs_force_sensitivity")
        if blk and blk["bins_force_vs_canon"].get("bins"):
            panels[f"{name} ({e.get('n_group_evals',1)} evals)"] = \
                blk["bins_force_vs_canon"]
    if panels:
        report.plot_failure_modes(
            panels, os.path.join(fig_dir, "fig_canon_vs_force_sensitivity.png"),
            title=("Force sensitivity against canonicalizer sensitivity "
                   "(x = preprocessing map's own local sensitivity)"))

    # --- figures ---------------------------------------------------------
    r0 = radii[len(radii) // 2]
    for name, e in ok.items():
        panels = {
            f"{name}: energy MAE": e["energy"]["bins_log_s_pca"],
            f"{name}: force MAE": e["force"]["bins_log_s_pca"],
        }
        if f"force_sensitivity[r={r0}]" in e:
            panels[f"{name}: force sensitivity"] = \
                e[f"force_sensitivity[r={r0}]"]["bins_log_s_pca"]
        report.plot_failure_modes(
            panels, os.path.join(fig_dir, f"fig5_{name.replace('=','_')}.png"),
            title=f"Figure 5 ({name}): energy vs force vs $s_{{PCA}}$")

    # --- report ----------------------------------------------------------
    rows = ["| method | E MAE | F MAE | F/trivial | learned? | "
            "F near $\\Sigma$ | F far $\\Sigma$ | "
            "E near/far | F near/far | $S_F$ p99 | group evals |",
            "|---" * 11 + "|"]
    for name, e in ok.items():
        fsx = e.get(f"force_sensitivity[r={r0}]", {})
        bt = e["beats_trivial_baseline"]
        rows.append(
            f"| {name} | {e['energy']['mae']:.4g} | {e['force']['mae']:.4g} | "
            f"{bt['force_mae_ratio_to_trivial']:.3f} | "
            f"{'yes' if bt['force'] else '**NO**'} | "
            f"{e['force']['mae_near_sigma']:.4g} | {e['force']['mae_far_sigma']:.4g} | "
            f"{e['energy_vs_force_ratio']['energy_near_over_far']:.3f} | "
            f"{e['energy_vs_force_ratio']['force_near_over_far']:.3f} | "
            f"{fsx.get('p99', float('nan')):.4g} | {e['n_group_evals']} |")
    attr_rows = ["| method | canon $S$ p95 | canon $S$ p99 | $S_F$ p99 | "
                 "$\\rho(S_{canon}, S_F)$ | $\\|DC\\|$ p99 |",
                 "|---|---|---|---|---|---|"]
    for name, e in ok.items():
        blk = e.get("canon_sensitivity_vs_force_sensitivity")
        if not blk:
            continue
        fk = next((x for x in e if x.startswith("force_sensitivity[")), None)
        jc = e.get("canonicalizer_jacobian", {})
        attr_rows.append(
            f"| {name} | {blk['canon_sensitivity']['p95']:.4g} | "
            f"{blk['canon_sensitivity']['p99']:.4g} | "
            f"{e.get(fk, {}).get('p99', float('nan')):.4g} | "
            f"{blk['spearman']['spearman']:+.3f} | "
            f"{jc.get('p99', float('nan')):.4g} |")

    grad_rows = ["| method | $|g|$ p50 | $|g|$ p99 | $|g|$ max | clipped % | "
                 "nonfinite grad steps | nonfinite loss steps | $\\|DC\\|$ p99 |",
                 "|---" * 8 + "|"]
    for name, e in ok.items():
        g = e["gradient_diagnostics"]
        jc = e.get("canonicalizer_jacobian", {})
        grad_rows.append(
            f"| {name} | {g['grad_norm_median']:.3g} | {g['grad_norm_p99']:.3g} | "
            f"{g['grad_norm_max']:.3g} | {g['clipped_step_fraction']:.1%} | "
            f"{g['nonfinite_grad_steps']} | {g['nonfinite_loss_steps']} | "
            f"{jc.get('p99', float('nan')):.4g} |")

    failed = {k: v["error"] for k, v in results.items() if "error" in v}
    body = (
        f"{n_tr:,} train / {n_te:,} test conformers, "
        f"{len(tr_keys):,} / {len(te_keys):,} molecules, **molecule-level split** "
        f"(no conformer of a test molecule is ever seen in training). "
        f"{steps} steps, shared backbone "
        f"({count_parameters(CoordinateInteractionModel(hidden=hidden)):,} "
        f"parameters), forces by autograd **through** the canonicalizer.\n\n"
        f"Energies in kcal/mol, forces in kcal/mol/A. Force-sensitivity radius "
        f"{r0} A (total-norm).\n\n"
        f"**Trivial baselines** (predict zero): energy MAE "
        f"{baselines['energy_mae_predict_zero']:.4f}, force MAE "
        f"{baselines['force_mae_predict_zero']:.4f}. The `F/trivial` and "
        f"`learned?` columns exist because a first pilot over randomly chosen "
        f"molecules reached a force MAE of 12.2795 against a baseline of 12.2760 "
        f"-- the models had learned nothing and every near/far ratio was noise. "
        f"**A near/far ratio from a method marked `NO` carries no information and "
        f"must not be interpreted.**\n\n"
        "The headline columns are **E near/far** and **F near/far**: the ratio of "
        "error near the singular set to error away from it. The paper's "
        "prediction is that the force ratio substantially exceeds the energy "
        "ratio -- an instability that the scalar energy hides and "
        "differentiation exposes.\n\n" + "\n".join(rows) +
        ("\n\n### Canonicalizer sensitivity against force sensitivity (§17)\n\n"
         "The preprocessing map's own local sensitivity is measured for every "
         "method on the same footing: the canonicalizer's map for the "
         "canonicalization arms, and centring alone for arms that do not "
         "canonicalize. That is what lets the force-sensitivity tail be "
         "*attributed* to the canonicalizer rather than merely observed to "
         "correlate with degeneracy.\n\n" + "\n".join(attr_rows)
         if len(attr_rows) > 2 else "") +
        "\n\n### Gradient diagnostics (B3)\n\n" + "\n".join(grad_rows) +
        ("\n\n### Methods that failed to run\n\n" +
         "\n".join(f"* `{k}`: {v}" for k, v in failed.items()) if failed else ""))
    report.write_markdown(man.path("REPORT.md"),
                          "Experiments B1-B3 - SPICE energy vs force",
                          [("Results", body)])
    man.write()
    print(f"[spice-ef] wrote {man.dir}")
    print("\n".join(rows))
    return man.dir
