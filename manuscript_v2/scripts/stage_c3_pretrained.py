"""Stage C3 -- pretrained ConvNeXt-Tiny (ImageNet-1k) on PatchCamelyon.

  python stage_c3_pretrained.py features          # frozen features of all 4 rotations
  python stage_c3_pretrained.py probe             # 5-seed linear + MLP probes, full sweep
  python stage_c3_pretrained.py pilot             # fine-tuning throughput pilot
  python stage_c3_pretrained.py finetune ARMS SEEDS STEPS

Images: 96x96 -> 224x224 bilinear (antialias off), ImageNet normalisation; the C4
orbit is taken on the upsampled image (rot90 is an exact pixel permutation there).
Scores and thresholds: the same 96x96 polynomial scores and locked validation
thresholds as Stages C1/C2.  ConvNeXt uses LayerNorm (sample-independent), so the
variable number of active branches cannot perturb normalisation statistics.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mafw  # noqa: E402
import pcam_data  # noqa: E402
import pcam_metrics as PM  # noqa: E402
import stage_c_calibrate  # noqa: E402

RUNS = os.path.join(mafw.REPO, "runs", "v3", "c3")
OUT = os.path.join(mafw.LOG_DIR, "c3")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
N_TRAIN_PROBE = 40000
SEEDS = (0, 1, 2, 3, 4)


def prep(xb_uint8_nhwc, device):
    x = pcam_data.to_float(xb_uint8_nhwc.to(device))
    x = F.interpolate(x, size=224, mode="bilinear", align_corners=False, antialias=False)
    return (x - MEAN.to(device)) / STD.to(device)


def backbone(pretrained=True):
    w = torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.convnext_tiny(weights=w)
    return m


class Feat(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.features, self.avgpool = m.features, m.avgpool
        self.norm = m.classifier[0]

    def forward(self, x):
        return self.norm(self.avgpool(self.features(x))).flatten(1)


def probe_train_index():
    _, m = pcam_data.load("train")
    rng = np.random.default_rng(0)
    y = m["y"]
    pool = np.arange(y.size)
    return np.sort(np.concatenate([rng.choice(pool[y == 1], N_TRAIN_PROBE // 2, replace=False),
                                   rng.choice(pool[y == 0], N_TRAIN_PROBE // 2, replace=False)]))


@torch.no_grad()
def features(device="cuda", bs=128):
    os.makedirs(RUNS, exist_ok=True)
    f = Feat(backbone()).to(device).eval().to(memory_format=torch.channels_last)
    for split in ("val", "test", "train"):
        path = os.path.join(RUNS, f"feat_{split}.npy")
        if os.path.exists(path):
            continue
        x, m = pcam_data.load(split)
        idx = probe_train_index() if split == "train" else np.arange(x.shape[0])
        out = np.zeros((idx.size, 4, 768), np.float16)
        t0 = time.perf_counter()
        for a in range(0, idx.size, bs):
            xb = prep(torch.from_numpy(np.asarray(x[idx[a:a + bs]])), device)
            orb = mafw.c4_orbit(xb)
            B = xb.shape[0]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = f(orb.reshape(B * 4, 3, 224, 224).contiguous(memory_format=torch.channels_last))
            out[a:a + B] = z.float().reshape(B, 4, -1).cpu().numpy()
        np.save(path, out)
        if split == "train":
            np.save(os.path.join(RUNS, "feat_train_index.npy"), idx)
        print(split, out.shape, f"{time.perf_counter() - t0:.0f}s", flush=True)


def probe(device="cuda"):
    th = stage_c_calibrate.load()
    ftr = torch.from_numpy(np.load(os.path.join(RUNS, "feat_train.npy")).astype(np.float32))
    idx = np.load(os.path.join(RUNS, "feat_train_index.npy"))
    _, mtr = pcam_data.load("train")
    ytr = torch.from_numpy(mtr["y"][idx])
    _, mv = pcam_data.load("val")
    _, mt = pcam_data.load("test")
    fv = torch.from_numpy(np.load(os.path.join(RUNS, "feat_val.npy")).astype(np.float32))
    ft = torch.from_numpy(np.load(os.path.join(RUNS, "feat_test.npy")).astype(np.float32))
    mu, sd = ftr.mean((0, 1)), ftr.std((0, 1)) + 1e-6
    names = ["hard", "uniform", "softmax"] + [f"{k}@{b}" for b in th["budgets"]
                                              for k in ("sparsemax", "smooth", "randalloc", "oracle")]
    out = {"probe_train_n": int(idx.size), "train_index_hash": mafw.array_hash(idx), "results": {}}
    for kind in ("linear", "mlp"):
        per_seed = {}
        for seed in SEEDS:
            torch.manual_seed(seed)
            head = (nn.Linear(768, 2) if kind == "linear" else
                    nn.Sequential(nn.Linear(768, 256), nn.GELU(), nn.Linear(256, 2))).to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
            g = torch.Generator().manual_seed(seed)
            X = ((ftr - mu) / sd).to(device)
            Y = ytr.to(device)
            steps = 6000
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
            for st in range(steps):            # C4-augmented probe: random rotation's features
                b = torch.randint(0, X.shape[0], (256,), generator=g).to(device)
                k = torch.randint(0, 4, (256,), generator=g).to(device)
                loss = F.cross_entropy(head(X[b, k]), Y[b])
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            head.eval()
            res = {}
            with torch.no_grad():
                for split, fs, meta in (("val", fv, mv), ("test", ft, mt)):
                    L = head(((fs - mu) / sd).to(device)).double().cpu().numpy()
                    D_full, h_full, diag = PM.frame_diagnostics(meta, L)
                    res[split] = {"diagnostics": diag,
                                  "identity_single_pass_auroc": mafw.auroc(L[:, 0, 1] - L[:, 0, 0], meta["y"])}
                    for n in names:
                        if split == "val" and n.startswith("oracle"):
                            continue
                        res[split][n], _ = PM.operating_point(th, meta, L, n, D_full, h_full)
            per_seed[seed] = res
            print(kind, seed, {n: round(res["test"][n]["auroc"], 4)
                               for n in ("hard", "uniform", "sparsemax@1.35", "randalloc@1.35")}, flush=True)
        summ = {n: {"auroc": PM.mean_sd({s: r["test"][n]["auroc"] for s, r in per_seed.items()}),
                    "mean_n_eval_test": PM.mean_sd({s: r["test"][n]["mean_n_eval"] for s, r in per_seed.items()}),
                    "R_t_mean": PM.mean_sd({s: r["test"][n]["R_t"]["mean"] for s, r in per_seed.items()})}
                for n in names}
        auc = lambda n: {s: r["test"][n]["auroc"] for s, r in per_seed.items()}  # noqa: E731
        paired = {}
        for b in th["budgets"]:
            for k in ("sparsemax", "smooth"):
                a = f"{k}@{b}"
                for ref in ("uniform", "hard", f"randalloc@{b}", f"oracle@{b}"):
                    paired[f"{a} - {ref}"] = PM.paired_summary(auc(a), auc(ref))
        gate = {"envelope_violations": sum(1 for r in per_seed.values() for sp in ("val", "test")
                                           for v in r[sp].values() if isinstance(v, dict)
                                           and "envelope" in v and not v["envelope"]["holds"]),
                "R_bound_violations": sum(v.get("R_bound_violations", 0) for r in per_seed.values()
                                          for sp in ("val", "test") for v in r[sp].values()
                                          if isinstance(v, dict))}
        out["results"][kind] = {"summary": summ, "paired_auroc": paired, "gate": gate,
                                "per_seed": {str(k): v for k, v in per_seed.items()}}
    out["git_sha"] = mafw.git_sha()
    mafw.dump_json(out, os.path.join(OUT, "c3_probe.json"))


# ---------------------------------------------------------------------------
# fine-tuning
# ---------------------------------------------------------------------------

def ft_spec(name, th):
    base, _, b = name.partition("@")
    if base in ("raw", "aug"):
        return {"name": name, "kind": "plain", "augment": base == "aug"}
    if base == "hard":
        return {"name": name, "kind": "frame", "weights": "hard"}
    if base in ("uniform", "uniform_mc"):
        return {"name": name, "kind": "frame", "weights": "uniform",
                "steps_factor": 0.25 if base == "uniform_mc" else 1.0}
    if base == "sparsemax_pred":
        return {"name": name, "kind": "frame", "weights": "sparsemax", "t": th["sparsemax"][b]["t"]}
    if base == "randalloc":
        return {"name": name, "kind": "frame", "weights": "randalloc", "p": th["random_allocation_p"][b]}
    raise ValueError(name)


def ft_weights(spec, s, u):
    if spec["weights"] == "randalloc":
        return mafw.random_allocation_weights(s, u, spec["p"])
    return mafw.weights_for(spec["weights"], s, spec.get("t"))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        m = backbone()
        m.classifier[2] = nn.Linear(768, 2)
        self.m = m

    def forward(self, x):
        return self.m(x.contiguous(memory_format=torch.channels_last)).float()


def ft_forward(spec, net, xb, s, u, gen):
    B = xb.shape[0]
    if spec["kind"] == "plain":
        if spec["augment"] and net.training:
            k = torch.randint(0, 4, (B,), generator=gen).to(xb.device)
            xb = mafw.c4_orbit(xb)[torch.arange(B, device=xb.device), k]
        return net(xb), B
    w = ft_weights(spec, s, u).float()
    orb = mafw.c4_orbit(xb)
    n = int((w > 0).sum())
    if n == 4 * B:
        return mafw.dense_weighted_forward(net, orb, w), n
    return mafw.dynamic_sparse_forward(net, orb, w, deterministic=True), n


def finetune_one(arm, seed, steps, batch=32, lr=1e-4, device="cuda", max_steps=None):
    th = stage_c_calibrate.load()
    spec = ft_spec(arm, th)
    tag = arm.replace("@", "_at_")
    ev_path = os.path.join(RUNS, "eval", tag, f"seed{seed}.npz")
    log_path = os.path.join(OUT, "finetune", f"{tag}_seed{seed}.json")
    if max_steps is None and os.path.exists(ev_path) and os.path.exists(log_path):
        print("skip", arm, seed); return None
    x, m = pcam_data.load("train")
    y, s_all, u_all = (torch.from_numpy(m[k]) for k in ("y", "scores", "u"))
    torch.manual_seed(seed)
    net = Net().to(device).to(memory_format=torch.channels_last)
    head_hash = mafw.state_hash(net.m.classifier)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    steps_eff = int(round(steps * spec.get("steps_factor", 1.0)))
    if max_steps:
        steps_eff = min(steps_eff, max_steps)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps_eff, pct_start=0.1)
    rng = np.random.default_rng(10_000 + seed)
    order = rng.integers(0, y.numel(), (steps_eff, batch))
    gen = torch.Generator().manual_seed(20_000 + seed)
    net.train()
    t0, evals, losses, st_times = time.perf_counter(), 0, [], []
    for step in range(steps_eff):
        ts = time.perf_counter()
        idx = np.sort(order[step])
        xb = prep(torch.from_numpy(np.asarray(x[idx])), device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, n = ft_forward(spec, net, xb, s_all[idx].to(device), u_all[idx].to(device), gen)
        loss = F.cross_entropy(logits, y[idx].to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        evals += n
        losses.append(float(loss.detach()))
        if step >= 5:
            torch.cuda.synchronize(); st_times.append(time.perf_counter() - ts)
    info = {"arm": arm, "seed": seed, "steps": steps_eff, "batch": batch, "lr": lr,
            "optimizer": "AdamW wd=0.05, OneCycle, bf16 autocast, grad-clip 1.0",
            "head_init_hash": head_hash, "minibatch_order_hash": mafw.array_hash(order),
            "encoder_evals_per_sample": evals / (steps_eff * batch),
            "median_step_seconds": float(np.median(st_times)) if st_times else None,
            "train_seconds": time.perf_counter() - t0, "final_loss": float(np.mean(losses[-50:])),
            "peak_mem_GB": torch.cuda.max_memory_allocated() / 2 ** 30, "git_sha": mafw.git_sha()}
    if max_steps:
        return info
    net.eval()
    res = {}
    with torch.no_grad():
        for split in ("val", "test"):
            xs, ms = pcam_data.load(split)
            L = []
            for a in range(0, xs.shape[0], 128):
                xb = prep(torch.from_numpy(np.asarray(xs[a:a + 128])), device)
                orb = mafw.c4_orbit(xb)
                B = xb.shape[0]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    L.append(net(orb.reshape(B * 4, 3, 224, 224)).reshape(B, 4, 2).cpu())
            res[split] = torch.cat(L).numpy()
    os.makedirs(os.path.dirname(ev_path), exist_ok=True)
    np.savez_compressed(ev_path, val=res["val"], test=res["test"])
    _, mt = pcam_data.load("test")
    if spec["kind"] == "plain":
        h = res["test"][:, 0]
    else:
        w = ft_weights(spec, torch.from_numpy(mt["scores"]), torch.from_numpy(mt["u"])).numpy()
        h = (w[..., None] * res["test"]).sum(1)
    info["test_auroc_native"] = mafw.auroc(h[:, 1] - h[:, 0], mt["y"])
    mafw.dump_json(info, log_path)
    print(arm, seed, f"{info['train_seconds']:.0f}s", f"AUROC {info['test_auroc_native']:.4f}", flush=True)
    return info


def pilot():
    res = {}
    for arm in ("hard", "sparsemax_pred@1.35", "uniform"):
        res[arm] = finetune_one(arm, 0, 2000, max_steps=60)
        print(arm, res[arm]["median_step_seconds"], res[arm]["peak_mem_GB"], flush=True)
    mafw.dump_json(res, os.path.join(OUT, "c3_finetune_pilot.json"))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "features":
        features()
    elif cmd == "probe":
        probe()
    elif cmd == "pilot":
        pilot()
    elif cmd == "finetune":
        arms, seeds, steps = sys.argv[2].split(","), [int(s) for s in sys.argv[3].split(",")], int(sys.argv[4])
        for seed in seeds:
            for arm in arms:
                finetune_one(arm, seed, steps)
