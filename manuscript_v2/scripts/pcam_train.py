"""PatchCamelyon training / evaluation for Stages C1 (checkpoints) and C2 (Protocol B).

Tracks
  baseline   : BN CNN, C4-augmentation, 2,000 steps on a seed-specific 40k balanced
               subset -- recreates the baseline study's frozen checkpoints for C1.
  controlled : Track B-Controlled -- GroupNorm in EVERY arm, 5,000 steps.
  legacy     : Track B-Legacy -- original BN CNN on key arms; consistent BN protocol:
               identical 500-step single-pass (top-1 stream) warm-up, then BN running
               statistics frozen in every arm for the remaining steps.

Within a seed every arm shares the initial weights (same architecture) and the exact
minibatch index sequence.  Usage:
  python pcam_train.py --track controlled --arms hard,uniform --seeds 0,1,2,3,4
  python pcam_train.py --pilot
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mafw  # noqa: E402
import pcam_data  # noqa: E402
import stage_c_calibrate  # noqa: E402
from models_v3 import InvariantSpectrumNet, SmallCNNv3, count_params  # noqa: E402

RUNS = os.path.join(mafw.REPO, "runs", "v3", "pcam")
BUDGETS3 = (1.05, 1.35, 2.50)


def arm_spec(name: str, th: dict) -> dict:
    base, _, b = name.partition("@")
    spec = {"name": name, "base": base}
    if base == "raw":
        spec.update(kind="plain")
    elif base == "aug":
        spec.update(kind="plain", augment=True)
    elif base == "hard":
        spec.update(kind="frame", weights="hard")
    elif base == "zerofade":
        spec.update(kind="rep", weights="zerofade", t=th["zero_fade_t"]["t"])
    elif base == "softmax_rep":
        spec.update(kind="rep", weights="softmax", t=th["softmax_tau"]["tau"])
    elif base == "sparsemax_rep":
        spec.update(kind="rep", weights="sparsemax", t=th["sparsemax"][b]["t"], budget=float(b))
    elif base == "softmax_pred":
        spec.update(kind="frame", weights="softmax", t=th["softmax_tau"]["tau"])
    elif base in ("uniform", "uniform_mc"):
        spec.update(kind="frame", weights="uniform")
        if base == "uniform_mc":
            spec["steps_factor"] = 0.25          # 1,250-step matched-compute arm
    elif base == "sparsemax_pred":
        spec.update(kind="frame", weights="sparsemax", t=th["sparsemax"][b]["t"], budget=float(b))
    elif base == "smooth_pred":
        spec.update(kind="frame", weights="smooth", t=th["smooth"][b]["t"], budget=float(b))
    elif base == "randalloc":
        spec.update(kind="frame", weights="randalloc", p=th["random_allocation_p"][b],
                    budget=float(b))
    elif base == "invariant2d":
        spec.update(kind="spectrum")
    else:
        raise ValueError(name)
    return spec


def frame_weights(spec, scores, u=None):
    w = spec["weights"]
    if w == "randalloc":
        return mafw.random_allocation_weights(scores, u, spec["p"])
    return mafw.weights_for(w, scores, spec.get("t"))


def rep_input(spec, x, scores):
    orb = mafw.c4_orbit(x)
    if spec["weights"] == "zerofade":
        fade = mafw.zero_fade_factor(scores, spec["t"]).to(x.dtype)
        c = orb[torch.arange(x.shape[0], device=x.device), scores.argmax(-1)]
        return fade[:, None, None, None] * c
    w = mafw.weights_for(spec["weights"], scores, spec["t"]).to(x.dtype)
    return (w[:, :, None, None, None] * orb).sum(1)


def forward(spec, model, x, scores, u, gen=None, warmup=False):
    """Returns (logits, number of encoder evaluations)."""
    B = x.shape[0]
    kind = spec["kind"]
    if kind == "plain":
        if spec.get("augment") and model.training:
            k = torch.randint(0, 4, (B,), generator=gen, device="cpu").to(x.device)
            x = mafw.c4_orbit(x)[torch.arange(B, device=x.device), k]
        return model(x), B
    if kind == "spectrum":
        return model(x), B
    if kind == "rep":
        return model(rep_input(spec, x, scores)), B
    # frame
    if warmup:                                   # legacy BN warm-up: top-1 stream only
        w = mafw.hard_weights(scores)
    else:
        w = frame_weights(spec, scores, u)
    w = w.float()
    orb = mafw.c4_orbit(x)
    n = int((w > 0).sum())
    if n == B * 4:
        return mafw.dense_weighted_forward(model, orb, w), n
    return mafw.dynamic_sparse_forward(model, orb, w, deterministic=True), n


def build_model(spec, track):
    if spec["kind"] == "spectrum":
        return InvariantSpectrumNet()
    return SmallCNNv3(width=24, norm="gn" if track == "controlled" else "bn")


def freeze_bn(model):
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def train(spec, track, seed, steps, batch=64, lr=3e-4, n_train=None, device="cuda",
          log_every=100, max_steps=None):
    th_hash = stage_c_calibrate.load()["content_sha256"]
    x_tr, m_tr = pcam_data.load("train")
    y_tr = torch.from_numpy(m_tr["y"])
    s_tr = torch.from_numpy(m_tr["scores"])
    u_tr = torch.from_numpy(m_tr["u"])
    pool = np.arange(x_tr.shape[0])
    if n_train:                                   # seed-specific balanced subset
        rng0 = np.random.default_rng(seed)
        pos, neg = pool[m_tr["y"] == 1], pool[m_tr["y"] == 0]
        pool = np.sort(np.concatenate([rng0.choice(pos, n_train // 2, replace=False),
                                       rng0.choice(neg, n_train // 2, replace=False)]))
    torch.manual_seed(seed)
    model = build_model(spec, track).to(device)
    init_hash = mafw.state_hash(model)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(10_000 + seed)    # identical minibatch order across arms
    gen = torch.Generator().manual_seed(20_000 + seed)
    steps_eff = int(round(steps * spec.get("steps_factor", 1.0)))
    if max_steps:
        steps_eff = min(steps_eff, max_steps)
    warm = 500 if track == "legacy" else 0
    model.train()
    losses, evals, log = [], 0, []
    order = rng.integers(0, pool.size, (steps_eff, batch))
    t0 = time.perf_counter()
    step_times = []
    for step in range(steps_eff):
        if track == "legacy" and step == warm:
            freeze_bn(model)
        ts = time.perf_counter()
        idx = pool[order[step]]
        sidx = np.sort(idx)                       # sorted for mmap locality; labels follow
        xb = pcam_data.to_float(torch.from_numpy(np.asarray(x_tr[sidx])).to(device, non_blocking=True))
        yb = y_tr[sidx].to(device)
        sb = s_tr[sidx].to(device)
        ub = u_tr[sidx].to(device)
        logits, n = forward(spec, model, xb, sb, ub, gen, warmup=step < warm)
        loss = F.cross_entropy(logits, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        evals += n
        losses.append(float(loss.detach()))
        if step >= 10:
            torch.cuda.synchronize()
            step_times.append(time.perf_counter() - ts)
        if (step + 1) % log_every == 0:
            log.append({"step": step + 1, "loss": float(np.mean(losses[-log_every:]))})
    torch.cuda.synchronize()
    info = {"arm": spec["name"], "track": track, "seed": seed, "steps": steps_eff,
            "batch": batch, "lr": lr, "n_train_pool": int(pool.size),
            "train_pool_hash": mafw.array_hash(pool), "minibatch_order_hash": mafw.array_hash(order),
            "init_state_hash": init_hash, "final_state_hash": mafw.state_hash(model),
            "n_params": count_params(model), "encoder_evals_total": int(evals),
            "encoder_evals_per_sample": evals / (steps_eff * batch),
            "train_seconds": time.perf_counter() - t0,
            "median_step_seconds": float(np.median(step_times)) if step_times else None,
            "final_loss": float(np.mean(losses[-100:])), "loss_curve": log,
            "thresholds_sha256": th_hash, "git_sha": mafw.git_sha(),
            "legacy_bn_protocol": ("500-step top-1 warm-up then frozen BN running stats"
                                   if track == "legacy" else None)}
    return model, info


@torch.no_grad()
def eval_logits(spec, model, split, device="cuda", bs=512):
    """Frame/plain models: logits on all four rotations (N,4,2).  rep/spectrum: (N,2)."""
    x, m = pcam_data.load(split)
    s = torch.from_numpy(m["scores"])
    model.eval()
    out = []
    for a in range(0, x.shape[0], bs):
        xb = pcam_data.to_float(torch.from_numpy(np.asarray(x[a:a + bs])).to(device))
        if spec["kind"] in ("plain", "frame"):
            orb = mafw.c4_orbit(xb)
            B = xb.shape[0]
            out.append(model(orb.reshape(B * 4, *orb.shape[2:])).reshape(B, 4, -1).float().cpu())
        elif spec["kind"] == "rep":
            out.append(model(rep_input(spec, xb, s[a:a + bs].to(device))).float().cpu())
        else:
            out.append(model(xb).float().cpu())
    return torch.cat(out).numpy()


def paths(track, arm, seed):
    tag = arm.replace("@", "_at_")
    return (os.path.join(RUNS, "ckpt", track, tag, f"seed{seed}.pth"),
            os.path.join(RUNS, "eval", track, tag, f"seed{seed}.npz"),
            os.path.join(mafw.LOG_DIR, "pcam_train", track, f"{tag}_seed{seed}.json"))


def run_one(arm, track, seed, steps, n_train=None, device="cuda"):
    th = stage_c_calibrate.load()
    spec = arm_spec(arm, th)
    ck, ev, lg = paths(track, arm, seed)
    if os.path.exists(ev) and os.path.exists(lg):
        print(f"skip {track}/{arm}/seed{seed} (done)", flush=True)
        return
    print(f"[{track}] {arm} seed {seed} ...", flush=True)
    model, info = train(spec, track, seed, steps, n_train=n_train, device=device)
    os.makedirs(os.path.dirname(ck), exist_ok=True)
    torch.save(model.state_dict(), ck)
    t0 = time.perf_counter()
    val = eval_logits(spec, model, "val", device)
    test = eval_logits(spec, model, "test", device)
    info["eval_seconds"] = time.perf_counter() - t0
    os.makedirs(os.path.dirname(ev), exist_ok=True)
    np.savez_compressed(ev, val=val.astype(np.float32), test=test.astype(np.float32))
    info["eval_file_hash"] = mafw.array_hash(test)
    # quick headline metric (single forward / weighted training-time rule)
    _, mt = pcam_data.load("test")
    info["test_auroc_native"] = native_auroc(spec, test, mt)
    mafw.dump_json(info, lg)
    print(f"   done in {info['train_seconds']:.0f}s train; native test AUROC "
          f"{info['test_auroc_native']:.4f}", flush=True)


def native_auroc(spec, logits, meta):
    """AUROC under the arm's own (training-time) inference rule."""
    y = meta["y"]
    if logits.ndim == 2:
        h = logits
    elif spec["kind"] == "plain":
        h = logits[:, 0]
    else:
        s = torch.from_numpy(meta["scores"])
        w = frame_weights(spec, s, torch.from_numpy(meta["u"])).numpy()
        h = (w[..., None] * logits).sum(1)
    return mafw.auroc(h[:, 1] - h[:, 0], y)


def pilot(device="cuda"):
    """100-step throughput pilot for every arm family; logs T_step and projected T_GPU."""
    th = stage_c_calibrate.load()
    arms = ["raw", "aug", "hard", "zerofade", "softmax_rep", "sparsemax_rep@1.35",
            "softmax_pred", "uniform", "sparsemax_pred@1.35", "smooth_pred@1.35",
            "randalloc@1.35", "invariant2d"]
    res = {}
    for a in arms:
        spec = arm_spec(a, th)
        _, info = train(spec, "controlled", 0, 5000, max_steps=100, device=device)
        res[a] = {"median_step_seconds": info["median_step_seconds"],
                  "encoder_evals_per_sample": info["encoder_evals_per_sample"]}
        print(a, res[a], flush=True)
    spec = arm_spec("hard", th)
    _, info = train(spec, "legacy", 0, 5000, max_steps=100, device=device)
    res["legacy/hard"] = {"median_step_seconds": info["median_step_seconds"]}
    # projected cost of the planned C2 grid
    plan = {"controlled": ["raw", "aug", "hard", "zerofade", "softmax_rep", "softmax_pred",
                           "uniform", "uniform_mc", "invariant2d"]
            + [f"{b}@{x}" for b in ("sparsemax_rep", "sparsemax_pred", "smooth_pred", "randalloc")
               for x in BUDGETS3],
            "legacy": ["hard", "aug", "sparsemax_pred@1.35", "uniform"]}
    total = 0.0
    for track, al in plan.items():
        for a in al:
            base = a.split("@")[0]
            key = a if a in res else (base if base in res else
                                      {"uniform_mc": "uniform"}.get(base, f"{base}@1.35"))
            T = res.get(key, res["hard"])["median_step_seconds"]
            steps = 1250 if base == "uniform_mc" else 5000
            total += 5 * steps * T
    res["projection"] = {"T_GPU_C2_hours_excl_eval": total / 3600.0,
                         "formula": "sum over arms of N_seeds * N_updates * T_step"}
    res["gpu_state"] = mafw.hardware_info()
    mafw.dump_json(res, os.path.join(mafw.LOG_DIR, "pcam_throughput_pilot.json"))
    print(res["projection"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="controlled")
    ap.add_argument("--arms", default="")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    if a.pilot:
        pilot()
    else:
        for seed in [int(s) for s in a.seeds.split(",")]:
            for arm in a.arms.split(","):
                run_one(arm, a.track, seed, a.steps, n_train=a.n_train)
