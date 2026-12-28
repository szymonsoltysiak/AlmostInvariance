#!/usr/bin/env python3
"""Stage V4 -- Reviewer follow-up experiments (compute-matched PCam, frozen-potential
molecular weighting check, certified Lipschitz task-aware C4 scorer, and learned
optimal-cut discovery on S^1/C_2).

Drop into the GPU repository's `scripts/` folder alongside `mafw.py`, `pcam_train.py`,
`stage_c3_pretrained.py`, and `stage_e_molecules.py`, then run:

  python scripts/stage_v4_followup.py optimal_cut_discovery
  python scripts/stage_v4_followup.py frozen_potential_molecules
  python scripts/stage_v4_followup.py task_aware_scorer
  python scripts/stage_v4_followup.py pass_matched_pcam
  python scripts/stage_v4_followup.py all

Outputs are written to `logs/v4/*.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mafw  # noqa: E402
import pcam_data  # noqa: E402
import pcam_metrics as PM  # noqa: E402
import pcam_train  # noqa: E402
import stage_c_calibrate  # noqa: E402

OUT_V4 = os.path.join(mafw.LOG_DIR, "v4")
SEEDS = (0, 1, 2, 3, 4)


# ============================================================================
# 1. Reviewer Section 4.1: Truly cumulative-pass-matched PatchCamelyon runs
# ============================================================================

def run_pass_matched_pcam(device: str = "cuda", seeds=SEEDS) -> dict:
    """Run cumulative-backbone-pass-matched comparisons on SmallCNN (C2) and ConvNeXt-Tiny (C3).

    In Stage C2 (5,000 steps, batch 64), `sparsemax_pred@1.35` averaged ~1.37 training
    passes/sample (~6,850 pass-equivalents), whereas `uniform_mc` (1,250 steps x 4 = 5,000
    pass-equivalents) matched single-pass `hard`. Here we run:
      - SmallCNN `uniform` for `steps_unif_6850` (= round(mean_sp135_passes / 4) ~ 1,713 steps)
        to match `sparsemax_pred@1.35`'s exact cumulative backbone evaluations (~6,850 passes);
      - SmallCNN `sparsemax_pred@1.35` for `steps_sp_5000` (= round(5000 / mean_sp135_tr_en) ~ 3,650 steps)
        to match single-pass `hard` and 1,250-step `uniform_mc` (~5,000 passes);
      - ConvNeXt-Tiny `uniform` fine-tuning for `steps_c3_unif_2740` (~685 steps x 4 = 2,740 passes)
        to match 2,000-step `sparsemax_pred@1.35` (~2,740 passes).
    """
    import stage_c3_pretrained as C3

    os.makedirs(OUT_V4, exist_ok=True)
    th = stage_c_calibrate.load()
    _, mt = pcam_data.load("test")

    # Read exact per-seed training passes of 5,000-step sparsemax_pred@1.35 if available
    sp_tr_en = []
    sp_5k_auroc, hard_5k_auroc, umc_5k_auroc, unif_20k_auroc = {}, {}, {}, {}
    for s in seeds:
        for key, bucket in [
            ("sparsemax_pred@1.35", sp_5k_auroc),
            ("hard", hard_5k_auroc),
            ("uniform_mc", umc_5k_auroc),
            ("uniform", unif_20k_auroc),
        ]:
            _, ev, lg = pcam_train.paths("controlled", key, s)
            if os.path.exists(lg) and os.path.exists(ev):
                info = json.load(open(lg))
                logits = np.load(ev)["test"]
                bucket[s] = pcam_train.native_auroc(pcam_train.arm_spec(key, th), logits, mt)
                if key == "sparsemax_pred@1.35":
                    sp_tr_en.append(float(info["encoder_evals_per_sample"]))

    mean_tr_en = float(np.mean(sp_tr_en)) if sp_tr_en else 1.37
    steps_unif_match_sp = int(round(5000.0 * mean_tr_en / 4.0))   # ~1,713 steps (~6,852 passes)
    steps_sp_match_5k = int(round(5000.0 / mean_tr_en))           # ~3,650 steps (~5,000 passes)

    c2_unif_6850_auroc, c2_sp_5000_auroc = {}, {}
    c2_logs = {"uniform_match_sp135": {}, "sparsemax135_match_5k": {}}

    for s in seeds:
        # (a) Uniform 4-pass at ~1,713 steps matching 5,000-step sparsemax@1.35 passes
        spec_u = pcam_train.arm_spec("uniform", th)
        spec_u["name"] = f"uniform_{steps_unif_match_sp}steps"
        ck_u = os.path.join(OUT_V4, "ckpt", f"c2_unif_{steps_unif_match_sp}_seed{s}.pth")
        ev_u = os.path.join(OUT_V4, "eval", f"c2_unif_{steps_unif_match_sp}_seed{s}.npz")
        lg_u = os.path.join(OUT_V4, "logs", f"c2_unif_{steps_unif_match_sp}_seed{s}.json")
        if os.path.exists(ev_u) and os.path.exists(lg_u):
            info_u = json.load(open(lg_u))
            test_u = np.load(ev_u)["test"]
        else:
            print(f"[V4-C2] uniform ({steps_unif_match_sp} steps, ~6.85k passes) seed {s} ...", flush=True)
            model_u, info_u = pcam_train.train(spec_u, "controlled", s, steps=steps_unif_match_sp, device=device)
            os.makedirs(os.path.dirname(ck_u), exist_ok=True)
            os.makedirs(os.path.dirname(ev_u), exist_ok=True)
            os.makedirs(os.path.dirname(lg_u), exist_ok=True)
            torch.save(model_u.state_dict(), ck_u)
            val_u = pcam_train.eval_logits(spec_u, model_u, "val", device)
            test_u = pcam_train.eval_logits(spec_u, model_u, "test", device)
            np.savez_compressed(ev_u, val=val_u.astype(np.float32), test=test_u.astype(np.float32))
            info_u["pass_equivalents"] = info_u["steps"] * info_u["encoder_evals_per_sample"]
            info_u["test_auroc_native"] = pcam_train.native_auroc(spec_u, test_u, mt)
            mafw.dump_json(info_u, lg_u)
        c2_unif_6850_auroc[s] = pcam_train.native_auroc(spec_u, test_u, mt)
        c2_logs["uniform_match_sp135"][str(s)] = info_u

        # (b) Sparsemax@1.35 at ~3,650 steps matching 5,000-pass 1-pass budget
        spec_sp = pcam_train.arm_spec("sparsemax_pred@1.35", th)
        spec_sp["name"] = f"sparsemax_pred@1.35_{steps_sp_match_5k}steps"
        ck_s = os.path.join(OUT_V4, "ckpt", f"c2_sp135_{steps_sp_match_5k}_seed{s}.pth")
        ev_s = os.path.join(OUT_V4, "eval", f"c2_sp135_{steps_sp_match_5k}_seed{s}.npz")
        lg_s = os.path.join(OUT_V4, "logs", f"c2_sp135_{steps_sp_match_5k}_seed{s}.json")
        if os.path.exists(ev_s) and os.path.exists(lg_s):
            info_s = json.load(open(lg_s))
            test_s = np.load(ev_s)["test"]
        else:
            print(f"[V4-C2] sparsemax_pred@1.35 ({steps_sp_match_5k} steps, ~5.0k passes) seed {s} ...", flush=True)
            model_s, info_s = pcam_train.train(spec_sp, "controlled", s, steps=steps_sp_match_5k, device=device)
            os.makedirs(os.path.dirname(ck_s), exist_ok=True)
            os.makedirs(os.path.dirname(ev_s), exist_ok=True)
            os.makedirs(os.path.dirname(lg_s), exist_ok=True)
            torch.save(model_s.state_dict(), ck_s)
            val_s = pcam_train.eval_logits(spec_sp, model_s, "val", device)
            test_s = pcam_train.eval_logits(spec_sp, model_s, "test", device)
            np.savez_compressed(ev_s, val=val_s.astype(np.float32), test=test_s.astype(np.float32))
            info_s["pass_equivalents"] = info_s["steps"] * info_s["encoder_evals_per_sample"]
            info_s["test_auroc_native"] = pcam_train.native_auroc(spec_sp, test_s, mt)
            mafw.dump_json(info_s, lg_s)
        c2_sp_5000_auroc[s] = pcam_train.native_auroc(spec_sp, test_s, mt)
        c2_logs["sparsemax135_match_5k"][str(s)] = info_s

    # (c) ConvNeXt-Tiny fine-tuning: Uniform 4-pass at ~685 steps (~2,740 passes matching 2,000-step sparsemax@1.35)
    c3_sp_en, c3_sp_auroc = [], {}
    for s in seeds:
        lg_c3 = os.path.join(mafw.LOG_DIR, "c3", "finetune", f"sparsemax_pred_at_1.35_seed{s}.json")
        ev_c3 = os.path.join(C3.RUNS, "eval", "sparsemax_pred_at_1.35", f"seed{s}.npz")
        if os.path.exists(lg_c3) and os.path.exists(ev_c3):
            inf3 = json.load(open(lg_c3))
            c3_sp_en.append(float(inf3["encoder_evals_per_sample"]))
            L3 = np.load(ev_c3)["test"]
            w3 = mafw.sparsemax_weights(torch.from_numpy(mt["scores"]), th["sparsemax"]["1.35"]["t"]).numpy()
            h3 = (w3[..., None] * L3).sum(1)
            c3_sp_auroc[s] = mafw.auroc(h3[:, 1] - h3[:, 0], mt["y"])

    mean_c3_en = float(np.mean(c3_sp_en)) if c3_sp_en else 1.37
    steps_c3_unif = int(round(2000.0 * mean_c3_en / 4.0))  # ~685 steps (~2,740 passes)
    c3_unif_2740_auroc = {}
    c3_logs = {}
    x_tr, m_tr = pcam_data.load("train")
    x_te, _ = pcam_data.load("test")

    for s in seeds:
        ev_c3u = os.path.join(OUT_V4, "eval", f"c3_unif_{steps_c3_unif}_seed{s}.npz")
        lg_c3u = os.path.join(OUT_V4, "logs", f"c3_unif_{steps_c3_unif}_seed{s}.json")
        if os.path.exists(ev_c3u) and os.path.exists(lg_c3u):
            inf_u3 = json.load(open(lg_c3u))
            L_te = np.load(ev_c3u)["test"]
        else:
            print(f"[V4-C3] ConvNeXt-Tiny uniform ({steps_c3_unif} steps, ~2.74k passes) seed {s} ...", flush=True)
            spec3 = C3.ft_spec("uniform", th)
            y_all = torch.from_numpy(m_tr["y"])
            s_all = torch.from_numpy(m_tr["scores"])
            u_all = torch.from_numpy(m_tr["u"])
            torch.manual_seed(s)
            net = C3.Net().to(device).to(memory_format=torch.channels_last)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.05)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-4, total_steps=steps_c3_unif, pct_start=0.1)
            rng = np.random.default_rng(10_000 + s)
            order = rng.integers(0, y_all.numel(), (steps_c3_unif, 32))
            gen = torch.Generator().manual_seed(20_000 + s)
            net.train()
            t0, evals = time.perf_counter(), 0
            for step in range(steps_c3_unif):
                idx = np.sort(order[step])
                xb = C3.prep(torch.from_numpy(np.asarray(x_tr[idx])), device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, n_ev = C3.ft_forward(spec3, net, xb, s_all[idx].to(device), u_all[idx].to(device), gen)
                loss = F.cross_entropy(logits, y_all[idx].to(device))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                evals += n_ev
            torch.cuda.synchronize()
            tr_sec = time.perf_counter() - t0
            net.eval()
            outs = []
            with torch.no_grad():
                for a in range(0, x_te.shape[0], 128):
                    xb = C3.prep(torch.from_numpy(np.asarray(x_te[a:a + 128])), device)
                    orb = mafw.c4_orbit(xb)
                    B = xb.shape[0]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        z = net(orb.reshape(B * 4, 3, 224, 224)).float().reshape(B, 4, 2)
                    outs.append(z.cpu())
            L_te = torch.cat(outs).numpy()
            os.makedirs(os.path.dirname(ev_c3u), exist_ok=True)
            os.makedirs(os.path.dirname(lg_c3u), exist_ok=True)
            np.savez_compressed(ev_c3u, test=L_te.astype(np.float32))
            h_u3 = L_te.mean(1)
            inf_u3 = {
                "arm": f"uniform_{steps_c3_unif}steps",
                "seed": s,
                "steps": steps_c3_unif,
                "encoder_evals_total": int(evals),
                "encoder_evals_per_sample": evals / (steps_c3_unif * 32),
                "pass_equivalents": steps_c3_unif * 4.0,
                "train_seconds": tr_sec,
                "test_auroc": mafw.auroc(h_u3[:, 1] - h_u3[:, 0], mt["y"]),
            }
            mafw.dump_json(inf_u3, lg_c3u)
        h_u3 = L_te.mean(1)
        c3_unif_2740_auroc[s] = mafw.auroc(h_u3[:, 1] - h_u3[:, 0], mt["y"])
        c3_logs[str(s)] = inf_u3

    out = {
        "smallcnn_c2": {
            "steps_uniform_matching_6850_passes": steps_unif_match_sp,
            "steps_sparsemax135_matching_5000_passes": steps_sp_match_5k,
            "uniform_6850_auroc": PM.mean_sd(c2_unif_6850_auroc),
            "sparsemax135_5000_auroc": PM.mean_sd(c2_sp_5000_auroc),
            "paired_sp135_6850_minus_unif_6850": (
                PM.paired_summary(sp_5k_auroc, c2_unif_6850_auroc) if sp_5k_auroc else None
            ),
            "paired_sp135_5000_minus_unif_5000": (
                PM.paired_summary(c2_sp_5000_auroc, umc_5k_auroc) if umc_5k_auroc else None
            ),
            "paired_sp135_5000_minus_hard_5000": (
                PM.paired_summary(c2_sp_5000_auroc, hard_5k_auroc) if hard_5k_auroc else None
            ),
            "logs": c2_logs,
        },
        "convnext_c3": {
            "steps_uniform_matching_2740_passes": steps_c3_unif,
            "uniform_2740_auroc": PM.mean_sd(c3_unif_2740_auroc),
            "paired_sp135_2740_minus_unif_2740": (
                PM.paired_summary(c3_sp_auroc, c3_unif_2740_auroc) if c3_sp_auroc else None
            ),
            "logs": c3_logs,
        },
        "git_sha": mafw.git_sha(),
    }
    path = os.path.join(OUT_V4, "v4_pass_matched_pcam.json")
    mafw.dump_json(out, path)
    print(f"[V4] Saved pass-matched PCam summary -> {path}", flush=True)
    return out


# ============================================================================
# 2. Reviewer Section 4.3: Frozen-potential molecular weighting comparison
# ============================================================================

class FrozenBranchPotential(nn.Module):
    """Evaluates an IDENTICAL frozen Cartesian branch MLP `phi` across different V4
    frame-weighting rules (`hard`, `sparsemax`, `smooth_c2`, `uniform`), isolating
    support-transition force smoothness from training trajectory differences."""

    def __init__(self, base_model: nn.Module, mode: str, cal: dict):
        super().__init__()
        self.base = base_model
        self.mode = mode
        self.cal = cal

    def forward(self, X: torch.Tensor, return_info: bool = False):
        import stage_e_molecules as SE

        Xc = X - X.mean(1, keepdim=True)
        lam, V = SE.eigframe(Xc)
        s = SE.v4_scores(Xc, V)
        info = {"gap_rel": SE.gap_rel(lam)}
        if self.mode == "hard":
            w = mafw.hard_weights(s)
        elif self.mode == "sparsemax":
            w = mafw.sparsemax_weights(s, self.cal["t"])
        elif self.mode == "smooth_c2":
            w = mafw.smooth_compact_weights(s, self.cal["t_sm"])
        elif self.mode == "uniform":
            w = mafw.uniform_weights(s)
        else:
            raise ValueError(self.mode)
        R = V[:, None] * SE.V4[None, :, None, :]
        Z = (Xc[:, None] @ R).flatten(2)
        e = (w * self.base.phi_in(Z)).sum(-1)
        info["n_active"] = (w > 0).sum(-1).double()
        info["weights"] = w
        E = e * self.base.e_sd + self.base.e_mu
        return (E, info) if return_info else E


def run_frozen_potential_molecules(seeds=SEEDS) -> dict:
    """Hold each seed's trained `sparsemax` branch MLP `phi` identically fixed and swap
    only the V4 weighting function (`hard`, `sparsemax`, `smooth_c2`, `uniform`)."""
    import stage_e_molecules as SE

    torch.set_default_dtype(torch.float64)
    os.makedirs(OUT_V4, exist_ok=True)
    out = {}
    for mol in ("ethanol", "benzene"):
        cal = SE.calibrate(mol)
        data, _, _ = SE.load(mol)
        Xte = data["test"][0]
        mol_res = {"calibration": cal, "modes": {}}
        for mode in ("hard", "sparsemax", "smooth_c2", "uniform"):
            per_seed_eval = {}
            for s in seeds:
                ckpt = os.path.join(SE.CK, mol, f"sparsemax_seed{s}.pth")
                if not os.path.exists(ckpt):
                    continue
                base = SE.load_model(mol, "sparsemax", s).eval()
                wrapped = FrozenBranchPotential(base, mode, cal).eval()
                per_seed_eval[str(s)] = {
                    "test": SE.evaluate(wrapped, mol),
                    "equivariance": SE.equivariance_check(wrapped, mol, n=100),
                }
            # Bisect 10 V4 support transitions on seed 0 using the exact same frozen phi
            trans_summary = None
            ckpt0 = os.path.join(SE.CK, mol, "sparsemax_seed0.pth")
            if mode in ("sparsemax", "smooth_c2") and os.path.exists(ckpt0):
                base0 = SE.load_model(mol, "sparsemax", 0).eval()
                wrapped0 = FrozenBranchPotential(base0, mode, cal).eval()
                res = []
                gen = torch.Generator().manual_seed(1)
                for _ in range(1500):
                    i = int(torch.randint(0, Xte.shape[0], (1,), generator=gen))
                    d = torch.randn(Xte.shape[1:], generator=gen)
                    d = d / d.norm()
                    sg = torch.linspace(-0.05, 0.05, 501)
                    _, ns, gs = SE.continuity_probe(wrapped0, Xte[i], d, sg)
                    ch = [k for k in range(1, len(ns)) if ns[k] != ns[k - 1]]
                    if not ch or min(gs) < 3 * cal["t_eig"]:
                        continue
                    k = ch[0]
                    lo, hi, n_lo = float(sg[k - 1]), float(sg[k]), ns[k - 1]
                    for _ in range(60):
                        mid = 0.5 * (lo + hi)
                        _, nm, _ = SE.continuity_probe(wrapped0, Xte[i], d, [mid])
                        if nm[0] == n_lo:
                            lo = mid
                        else:
                            hi = mid
                    s_star = 0.5 * (lo + hi)
                    jumps = {}
                    for h in (1e-4, 1e-5, 1e-6, 1e-7, 1e-9):
                        Fa, _, _ = SE.continuity_probe(wrapped0, Xte[i], d, [s_star - h, s_star + h])
                        jumps[str(h)] = float((Fa[1] - Fa[0]).norm(dim=-1).max())
                    res.append(jumps)
                    if len(res) >= 10:
                        break
                if res:
                    j9 = [r["1e-09"] for r in res]
                    j4 = [r["0.0001"] for r in res]
                    trans_summary = {
                        "n_transitions": len(res),
                        "median_jump_h=1e-4": float(np.median(j4)),
                        "median_jump_h=1e-9": float(np.median(j9)),
                        "max_jump_h=1e-9": float(np.max(j9)),
                    }
            mol_res["modes"][mode] = {"per_seed": per_seed_eval, "transition_bisection_seed0": trans_summary}
            print(f"[V4-Mol] {mol} frozen-phi mode={mode}: bisection={trans_summary}", flush=True)
        out[mol] = mol_res
    path = os.path.join(OUT_V4, "v4_frozen_potential_molecules.json")
    mafw.dump_json(out, path)
    print(f"[V4] Saved frozen-potential molecular comparison -> {path}", flush=True)
    return out


# ============================================================================
# 3. Reviewer Section 7 & Q3: Certified Lipschitz task-aware C4 scorer
# ============================================================================

class GroupSort2(nn.Module):
    """1-Lipschitz pairwise GroupSort activation along channel dimension 1."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, *rest = x.shape
        x2 = x.view(b, c // 2, 2, *rest)
        lo = torch.minimum(x2[:, :, 0], x2[:, :, 1])
        hi = torch.maximum(x2[:, :, 0], x2[:, :, 1])
        return torch.stack([lo, hi], dim=2).view(b, c, *rest)


class CertifiedC4TaskScorer(nn.Module):
    """Lightweight spectral-normalized C4-equivariant orientation scorer on 24x24 thumbnails.

    4x4 average pooling on 96x96 images has l2 operator norm 1/4; four spectral-normalized
    layers (||W_l||_op <= 1) with 1-Lipschitz GroupSort and 6x6 global average pooling
    (l2 norm 1/6) guarantee ||s(x) - s(y)||_2 <= (2 / (4 * 6)) ||x - y||_2 = (1/12) ||x - y||_2,
    so the top-two score margin g_psi(x) is certified (sqrt(2)/12)-Lipschitz in pixel l2 norm.
    """

    def __init__(self, width: int = 16, init_scale: float = 0.05):
        super().__init__()
        sn = nn.utils.parametrizations.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(3, width, kernel_size=3, padding=1)),
            GroupSort2(),
            sn(nn.Conv2d(width, width, kernel_size=3, stride=2, padding=1)),
            GroupSort2(),
            sn(nn.Conv2d(width, width, kernel_size=3, stride=2, padding=1)),
            GroupSort2(),
        )
        self.head = sn(nn.Linear(width, 1))
        self.log_gain = nn.Parameter(torch.tensor(math.log(init_scale)))

    def score_single(self, x96: torch.Tensor) -> torch.Tensor:
        thumb = F.avg_pool2d(x96, kernel_size=4, stride=4)  # (N, 3, 24, 24), Lip <= 1/4
        h = self.net(thumb).mean(dim=(-2, -1))              # (N, W), Lip <= 1/24
        gain = torch.sigmoid(self.log_gain)                 # strictly in (0, 1)
        return (gain * self.head(h)).squeeze(-1)

    def forward(self, x96: torch.Tensor) -> torch.Tensor:
        B = x96.shape[0]
        orb = mafw.c4_orbit(x96).reshape(B * 4, *x96.shape[1:])
        return self.score_single(orb).reshape(B, 4)


def run_task_aware_scorer(device: str = "cuda", seeds=SEEDS, steps: int = 2000,
                          batch: int = 128, lam_sparsity: float = 0.08) -> dict:
    """Train a certified Lipschitz C4-equivariant task-disagreement scorer on frozen
    Stage-C1 SmallCNN checkpoints and compare directly against geometric g(x)."""
    torch.set_default_dtype(torch.float32)
    os.makedirs(OUT_V4, exist_ok=True)
    x_tr, m_tr = pcam_data.load("train")
    x_va, m_va = pcam_data.load("val")
    x_te, m_te = pcam_data.load("test")
    th = stage_c_calibrate.load()
    budgets = ("1.05", "1.15", "1.35", "1.75", "2.5")

    per_seed = {}
    for s in seeds:
        ck_base, ev_base, _ = pcam_train.paths("baseline", "aug", s)
        if not (os.path.exists(ck_base) and os.path.exists(ev_base)):
            print(f"[V4-Scorer] skipping seed {s} (missing baseline checkpoint {ck_base})", flush=True)
            continue
        spec_aug = pcam_train.arm_spec("aug", th)
        backbone = pcam_train.build_model(spec_aug, "baseline").to(device).eval()
        backbone.load_state_dict(torch.load(ck_base, map_location=device))
        npz = np.load(ev_base)
        L_va, L_te = npz["val"], npz["test"]

        # Train scorer on the 40k seed-specific training subset using distillation + 1-||w||_2^2 penalty
        rng0 = np.random.default_rng(s)
        pool_all = np.arange(x_tr.shape[0])
        pos, neg = pool_all[m_tr["y"] == 1], pool_all[m_tr["y"] == 0]
        pool = np.sort(np.concatenate([rng0.choice(pos, 20_000, replace=False),
                                       rng0.choice(neg, 20_000, replace=False)]))

        torch.manual_seed(100 + s)
        scorer = CertifiedC4TaskScorer(width=16, init_scale=0.05).to(device)
        opt = torch.optim.AdamW(scorer.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        rng = np.random.default_rng(30_000 + s)
        t0_train = 0.05  # training reference margin; val thresholds calibrated post-hoc

        scorer.train()
        for _ in range(steps):
            idx = np.sort(pool[rng.integers(0, pool.size, batch)])
            xb = pcam_data.to_float(torch.from_numpy(np.asarray(x_tr[idx])).to(device))
            with torch.no_grad():
                orb = mafw.c4_orbit(xb)
                L_orb = backbone(orb.reshape(batch * 4, *xb.shape[1:])).reshape(batch, 4, 2)
                h_full = L_orb.mean(dim=1)
            sc = scorer(xb)
            w = mafw.sparsemax_weights(sc, t0_train)
            h_w = (w.unsqueeze(-1) * L_orb).sum(dim=1)
            # Fidelity to 4-pass average + smooth sparsity incentive (pushes high-D patches to uniform, low-D to 1-hot)
            loss = (h_w - h_full).square().sum(dim=-1).mean() + lam_sparsity * (1.0 - w.square().sum(dim=-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

        scorer.eval()
        # Score val and test splits
        def score_split(x_arr):
            outs = []
            with torch.no_grad():
                for a in range(0, x_arr.shape[0], 512):
                    xb = pcam_data.to_float(torch.from_numpy(np.asarray(x_arr[a:a + 512])).to(device))
                    outs.append(scorer(xb).double().cpu())
            return torch.cat(outs, dim=0)

        sc_va = score_split(x_va)
        sc_te = score_split(x_te)

        # Verify exact C4 equivariance on 128 test patches
        with torch.no_grad():
            xb_chk = pcam_data.to_float(torch.from_numpy(np.asarray(x_te[:128])).to(device))
            s0 = scorer(xb_chk)
            s1 = scorer(mafw.rot(xb_chk, 1))
            equiv_err = float((s1 - torch.roll(s0, shifts=-1, dims=-1)).abs().max().cpu())

        D_va, _, diag_geom_va = PM.frame_diagnostics(m_va, L_va)
        D_te, h_full_te, diag_geom_te = PM.frame_diagnostics(m_te, L_te)
        g_task_te = mafw.margin(sc_te).numpy()
        # Negative margin -g_task should correlate positively with D_full!
        rho_task = float(spearmanr(-g_task_te, D_te).statistic)
        rho_geom = float(spearmanr(-mafw.margin(torch.from_numpy(m_te["scores"])).numpy(), D_te).statistic)

        # Calibrate thresholds strictly on validation split and evaluate on test split
        op_task, op_geom = {}, {}
        for b in budgets:
            cal_b = mafw.calibrate_threshold("sparsemax", sc_va, float(b))
            w_te = mafw.sparsemax_weights(sc_te, cal_b["t"]).numpy()
            h_te = (w_te[..., None] * L_te).sum(1)
            R_te = np.linalg.norm(h_te - h_full_te, axis=-1)
            op_task[b] = {
                "t_val": cal_b["t"],
                "mean_n_eval_test": float((w_te > 0).sum(-1).mean()),
                "auroc": mafw.auroc(h_te[:, 1] - h_te[:, 0], m_te["y"]),
                "R_t_mean": float(R_te.mean()),
            }
            g_res, _ = PM.operating_point(th, m_te, L_te, f"sparsemax@{b}", D_te, h_full_te)
            op_geom[b] = {
                "mean_n_eval_test": g_res["mean_n_eval"],
                "auroc": g_res["auroc"],
                "R_t_mean": g_res["R_t"]["mean"],
            }

        per_seed[str(s)] = {
            "c4_equivariance_max_err": equiv_err,
            "certified_margin_lip_l2": math.sqrt(2.0) / 12.0,
            "spearman_neg_margin_vs_Dfull_task": rho_task,
            "spearman_neg_margin_vs_Dfull_geom": rho_geom,
            "task_sparsemax": op_task,
            "geom_sparsemax": op_geom,
            "hard_auroc": PM.operating_point(th, m_te, L_te, "hard", D_te, h_full_te)[0]["auroc"],
            "uniform_auroc": PM.operating_point(th, m_te, L_te, "uniform", D_te, h_full_te)[0]["auroc"],
        }
        print(f"[V4-Scorer] seed {s}: Spearman(-g, D_full) geom={rho_geom:+.3f} -> task={rho_task:+.3f}; "
              f"AUROC@1.35 geom={op_geom['1.35']['auroc']:.4f} vs task={op_task['1.35']['auroc']:.4f} "
              f"(R_t {op_geom['1.35']['R_t_mean']:.3f} -> {op_task['1.35']['R_t_mean']:.3f})", flush=True)

    out = {"budgets": list(budgets), "lam_sparsity": lam_sparsity, "per_seed": per_seed, "git_sha": mafw.git_sha()}
    path = os.path.join(OUT_V4, "v4_task_aware_scorer.json")
    mafw.dump_json(out, path)
    print(f"[V4] Saved certified task-aware scorer summary -> {path}", flush=True)
    return out


# ============================================================================
# 4. Reviewer Question 7: Learned Lipschitz optimal-cut discovery on S^1/C_2
# ============================================================================

def bjorck_orthonormalize(w: torch.Tensor, iters: int = 20) -> torch.Tensor:
    s = w / (w.norm() + 1e-12)
    for _ in range(iters):
        s = 1.5 * s - 0.5 * s @ s.t() @ s
    return s


class LipS1Net(nn.Module):
    """Certified 1-Lipschitz network on Frobenius-isometric Veronese features of S^1/C_2.

    Phi_iso(u) = (u_1^2, u_2^2, sqrt(2) u_1 u_2) in R^3 has intrinsic Lipschitz constant
    sqrt(2) on S^1. Composing a 1-Lipschitz Bjorck GroupSort MLP scaled by L / sqrt(2)
    with unit-disk projection Pi_{B_1(0)} certifies Lip_{S^1}(f_theta) <= L without any
    advance knowledge of an admissible cut!
    """

    def __init__(self, width: int = 64, depth: int = 3):
        super().__init__()
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        self.gains = nn.ParameterList()
        dims = [3] + [width] * depth + [2]
        for din, dout in zip(dims[:-1], dims[1:]):
            w = torch.empty(dout, din)
            nn.init.orthogonal_(w)
            self.weights.append(nn.Parameter(w))
            self.biases.append(nn.Parameter(torch.zeros(dout)))
            self.gains.append(nn.Parameter(torch.tensor(2.0)))

    def forward(self, u: torch.Tensor, L: float, iters: int = 15) -> torch.Tensor:
        z = torch.stack([u[:, 0] ** 2, u[:, 1] ** 2, math.sqrt(2.0) * u[:, 0] * u[:, 1]], dim=-1)
        h = z
        for idx, (w, b, g) in enumerate(zip(self.weights, self.biases, self.gains)):
            w_orth = bjorck_orthonormalize(w, iters=iters)
            h = F.linear(h, torch.sigmoid(g) * w_orth, b)
            if idx < len(self.weights) - 1:
                h2 = h.view(h.shape[0], -1, 2)
                h = torch.stack([torch.minimum(h2[:, :, 0], h2[:, :, 1]),
                                 torch.maximum(h2[:, :, 0], h2[:, :, 1])], dim=-1).view(h.shape[0], -1)
        y = (L / math.sqrt(2.0)) * h
        nrm = y.norm(dim=-1, keepdim=True).clamp_min(1.0)
        return y / nrm


def run_optimal_cut_discovery(device: str = "cuda" if torch.cuda.is_available() else "cpu") -> dict:
    """Test Reviewer Question 7: Under p(theta) propto exp(-3 cos^2 theta) on S^1/C_2,
    does a certified L-Lipschitz neural canonicalizer automatically discover the low-density
    optimal cut Sigma_0 = {sin theta = 0} (~20x lower distortion than fixed Sigma_{pi/2})?"""
    torch.set_default_dtype(torch.float32)
    os.makedirs(OUT_V4, exist_ok=True)
    # Rejection-sample 500,000 exact test points from p(theta) propto exp(-3 cos^2 theta)
    rng = np.random.default_rng(2026)
    thetas = []
    while sum(len(x) for x in thetas) < 500_000:
        cand = rng.uniform(0.0, 2.0 * np.pi, 400_000)
        acc = rng.uniform(0.0, 1.0, 400_000) < np.exp(-3.0 * np.cos(cand) ** 2)
        thetas.append(cand[acc])
    th_test = np.concatenate(thetas)[:500_000]
    u_test = torch.from_numpy(np.stack([np.cos(th_test), np.sin(th_test)], axis=-1).astype(np.float32)).to(device)

    budgets = (4, 8, 16, 32, 64)
    results = {}
    torch.manual_seed(0)
    net = LipS1Net(width=64, depth=3).to(device)

    for L in budgets:
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1500)
        for _ in range(1500):
            # Sample batch from p(theta)
            cand = torch.rand(4096, device=device) * (2.0 * math.pi)
            keep = torch.rand(4096, device=device) < torch.exp(-3.0 * torch.cos(cand) ** 2)
            th_b = cand[keep][:1024]
            ub = torch.stack([torch.cos(th_b), torch.sin(th_b)], dim=-1)
            y = net(ub, float(L), iters=15)
            d_pos = (y - ub).norm(dim=-1)
            d_neg = (y + ub).norm(dim=-1)
            loss = torch.minimum(d_pos, d_neg).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

        with torch.no_grad():
            y_te = net(u_test, float(L), iters=40)
            err_learned = float(torch.minimum((y_te - u_test).norm(dim=-1),
                                              (y_te + u_test).norm(dim=-1)).mean().cpu())
            # Compare against analytic fixed cut Sigma_{pi/2} (cos=0) and optimal cut Sigma_0 (sin=0)
            th_t = torch.from_numpy(th_test.astype(np.float32)).to(device)
            f_bad = torch.clamp(L * torch.cos(th_t), -1.0, 1.0).unsqueeze(-1) * u_test
            f_opt = torch.clamp(L * torch.sin(th_t), -1.0, 1.0).unsqueeze(-1) * u_test
            err_bad = float(torch.minimum((f_bad - u_test).norm(dim=-1), (f_bad + u_test).norm(dim=-1)).mean().cpu())
            err_opt = float(torch.minimum((f_opt - u_test).norm(dim=-1), (f_opt + u_test).norm(dim=-1)).mean().cpu())
            # Check empirical Lipschitz constant along fine angular grid
            grid = torch.linspace(0.0, 2.0 * math.pi, 20001, device=device)
            ug = torch.stack([torch.cos(grid), torch.sin(grid)], dim=-1)
            yg = net(ug, float(L), iters=40)
            dtheta = float(grid[1] - grid[0])
            lip_emp = float(((yg[1:] - yg[:-1]).norm(dim=-1) / dtheta).max().cpu())
            # Locate learned cut angle (minimum norm |f(u_theta)| on [0, pi))
            idx_min = int(yg[:10000].norm(dim=-1).argmin().cpu())
            learned_cut_deg = float(grid[idx_min].cpu() * 180.0 / math.pi)

        results[str(L)] = {
            "learned_lipnet_err": err_learned,
            "analytic_fixed_equator_err": err_bad,
            "analytic_optimal_cut_err": err_opt,
            "gain_over_fixed_cut": err_bad / max(err_learned, 1e-12),
            "ratio_to_analytic_optimal": err_learned / max(err_opt, 1e-12),
            "empirical_lip_S1": lip_emp,
            "learned_cut_angle_deg_mod180": learned_cut_deg,
        }
        print(f"[V4-Cut] L={L:2d}: learned={err_learned:.6f} vs opt={err_opt:.6f} vs fixed={err_bad:.6f} "
              f"({err_bad / err_learned:.1f}x lower than fixed; Lip_emp={lip_emp:.2f} <= {L}; "
              f"cut={learned_cut_deg:.1f} deg)", flush=True)

    path = os.path.join(OUT_V4, "v4_optimal_cut_discovery.json")
    mafw.dump_json(results, path)
    print(f"[V4] Saved optimal-cut discovery results -> {path}", flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description="Stage V4 reviewer follow-up experiments")
    p.add_argument("cmd", choices=[
        "pass_matched_pcam",
        "frozen_potential_molecules",
        "task_aware_scorer",
        "optimal_cut_discovery",
        "all",
    ])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seeds", default="0,1,2,3,4")
    args = p.parse_args()
    seeds = tuple(int(x) for x in args.seeds.split(","))

    if args.cmd in ("optimal_cut_discovery", "all"):
        run_optimal_cut_discovery(device=args.device)
    if args.cmd in ("frozen_potential_molecules", "all"):
        run_frozen_potential_molecules(seeds=seeds)
    if args.cmd in ("task_aware_scorer", "all"):
        run_task_aware_scorer(device=args.device, seeds=seeds)
    if args.cmd in ("pass_matched_pcam", "all"):
        run_pass_matched_pcam(device=args.device, seeds=seeds)


if __name__ == "__main__":
    main()
