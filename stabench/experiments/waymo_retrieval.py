"""Waymo same-object retrieval -- Experiment A4 (plan §8, priority 4).

Scientific question
-------------------
What is the *practical* consequence?  Specifically: does avoiding
canonicalization instability by collapsing or averaging the representation
destroy the information needed to tell one physical object from another?

Task
----
Given one observation of a tracked object, retrieve another observation of the
**same physical object**.  Track ids are used only to build labels and splits,
never as model input (§8).

Two design choices make this a real re-identification task rather than a
near-duplicate lookup:

* **A minimum temporal gap** between query and positive.  Consecutive 10 Hz
  observations of a vehicle are almost identical point clouds, so retrieving a
  neighbouring frame would be trivial and would measure nothing.
* **Splitting by log**, so no track (and no scene, sensor calibration or weather
  condition) is shared between training and evaluation.

Why it discriminates between mechanisms
---------------------------------------
Pose canonicalization and identity preservation pull against each other here.
A hard selector keeps all the shape information but can hand the encoder a
180-degree-flipped object.  A collapsing relaxation is stable but throws away
the very horizontal structure that distinguishes a van from a sedan.  Group
averaging over coordinates is perfectly stable and perfectly uninformative.  An
invariant architecture never chooses a pose but cannot use directional
information at all.  Recall@1 near versus far from the singular set is where
those differences should show up.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import report
from ..datasets.lidar_objects import SequentialLidarObjects, batch_observations
from ..groups import Yaw
from ..methods import (YawGroupAveraging, YawIdentity, YawPCAHard,
                       YawRelaxedFrame)
from ..methods.base import as_canonical_fn
from ..methods.yaw import GroupAveragedModel
from ..metrics.degeneracy import (yaw_eigengap_normalized,
                                  yaw_sign_moment_normalized)
from ..models import InvariantPointEncoder, PointEncoder, count_parameters
from ..reproducibility import RunManifest
from ..stats import (conditioned_bins, grouped_bootstrap_ci,
                     paired_bootstrap_ci, spearman_ci, stratified_spearman)

DEFAULT_CACHE = os.path.join(os.environ.get("STABENCH_DATA", "data"), "cache",
                             "waymo-2.0.1-validation-vehicle")


class RetrievalModel(nn.Module):
    """Symmetry mechanism composed with a shared point encoder."""

    def __init__(self, mode, encoder, group, method=None, grid_size=12):
        super().__init__()
        self.mode = mode
        self.encoder = encoder
        self.group = group
        self.method = method
        self.grid_size = grid_size
        self.n_group_evals = grid_size if mode == "group_avg" else 1
        self._avg = (GroupAveragedModel(encoder, group, grid_size=grid_size)
                     if mode == "group_avg" else None)

    def forward(self, x):
        xc = x - x.mean(dim=1, keepdim=True)
        if self.mode == "augment":
            if self.training:
                g = self.group.sample(x.shape[0], device=x.device, dtype=x.dtype)
                xc = self.group.act(g, xc)
            return F.normalize(self.encoder(xc), dim=-1)
        if self.mode in ("raw", "invariant"):
            return F.normalize(self.encoder(xc), dim=-1)
        if self.mode == "canon":
            return F.normalize(self.encoder(self.method(xc).canonical), dim=-1)
        if self.mode == "group_avg":
            return F.normalize(self._avg(xc), dim=-1)
        raise ValueError(self.mode)


def _load_split(cache_dir, min_points, min_track_length, train_frac, seed):
    """Split by LOG so no track or scene is shared between train and test."""
    store = SequentialLidarObjects(cache_dir, "waymo", "2.0.1", "validation")
    logs = store.logs()
    if not logs:
        raise FileNotFoundError(
            f"no cached Waymo observations in {cache_dir}; run "
            f"'python -m stabench.run waymo-cache --segments 60' first")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(logs))
    n_tr = int(train_frac * len(logs))
    parts = {"train": [logs[i] for i in order[:n_tr]],
             "test": [logs[i] for i in order[n_tr:]]}
    out = {}
    for name, ls in parts.items():
        clouds, tracks, meta = [], [], []
        for log in ls:
            for tid, pts, m in store.tracks(log, min_length=min_track_length):
                keep = [(p, mm) for p, mm in zip(pts, m)
                        if mm["n_points"] >= min_points]
                if len(keep) < min_track_length:
                    continue
                for p, mm in keep:
                    clouds.append(p)
                    tracks.append(f"{log}|{tid}")
                    meta.append(mm)
        out[name] = {"clouds": clouds, "tracks": np.asarray(tracks),
                     "meta": meta, "logs": ls}
    return out, len(logs)


def _channel_decomposition(correct, s_yaw, s_sign, near=0.05, far=0.2):
    """Recall@1 in each of the four channel regions (plan §14).

    Vehicles sit near the sign stratum far more often than the eigengap
    stratum, so pooling both into one "near" bucket would average a populated
    region with an almost empty one.  Regions are reported with their counts so
    a thin cell is visible rather than quoted as if it were solid.
    """
    regions = {
        "near_eigengap_only": (s_yaw < near) & (s_sign > far),
        "near_sign_only": (s_sign < near) & (s_yaw > far),
        "near_both": (s_yaw < near) & (s_sign < near),
        "far_from_both": (s_yaw > far) & (s_sign > far),
    }
    out = {}
    for name, m in regions.items():
        out[name] = {"n": int(m.sum()),
                     "recall1": float(correct[m].mean()) if m.sum() else float("nan"),
                     "sufficient_sample": bool(m.sum() >= 30)}
    base = out["far_from_both"]["recall1"]
    for name in regions:
        r = out[name]["recall1"]
        out[name]["ratio_to_far"] = (r / base if base and np.isfinite(base)
                                     and np.isfinite(r) else float("nan"))
    return out


def _sample_pairs(tracks, meta, n_pairs, min_gap, rng):
    """Query/positive index pairs from the same track, at least ``min_gap`` frames
    apart in time (so a positive is never a near-duplicate neighbouring frame)."""
    by_track = {}
    for i, t in enumerate(tracks):
        by_track.setdefault(t, []).append(i)
    usable = [v for v in by_track.values() if len(v) > min_gap]
    if not usable:
        return np.zeros((0, 2), dtype=int)
    pairs = []
    for _ in range(n_pairs):
        idxs = usable[rng.integers(0, len(usable))]
        idxs = sorted(idxs, key=lambda i: meta[i]["timestamp"])
        a = rng.integers(0, len(idxs) - min_gap)
        b = rng.integers(a + min_gap, len(idxs))
        pairs.append((idxs[a], idxs[b]))
    return np.asarray(pairs, dtype=int)


def _train(model, data, device, n_points, steps, batch, lr, min_gap, seed,
           temperature=0.07, log_every=200):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    model.train()
    t0 = time.perf_counter()
    losses = []
    for step in range(steps):
        pairs = _sample_pairs(data["tracks"], data["meta"], batch, min_gap, rng)
        if pairs.shape[0] < 2:
            break
        xa = batch_observations([data["clouds"][i] for i in pairs[:, 0]],
                                n_points, device=device, seed=seed + step)
        xb = batch_observations([data["clouds"][i] for i in pairs[:, 1]],
                                n_points, device=device, seed=seed + step + 1)
        za, zb = model(xa), model(xb)
        # InfoNCE with in-batch negatives; different rows are different tracks
        # with high probability, and a duplicated track only softens the loss.
        logits = za @ zb.t() / temperature
        labels = torch.arange(za.shape[0], device=device)
        loss = 0.5 * (F.cross_entropy(logits, labels)
                      + F.cross_entropy(logits.t(), labels))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        losses.append(float(loss))
        if log_every and (step + 1) % log_every == 0:
            print(f"    step {step+1}/{steps} loss {np.mean(losses[-50:]):.4f}",
                  flush=True)
    return {"final_loss": float(np.mean(losses[-50:])) if losses else float("nan"),
            "train_seconds": time.perf_counter() - t0, "steps": len(losses)}


@torch.no_grad()
def _embed(model, clouds, device, n_points, batch=256, seed=0):
    model.eval()
    out = []
    for s in range(0, len(clouds), batch):
        x = batch_observations(clouds[s:s + batch], n_points, device=device,
                               seed=seed)
        out.append(model(x).cpu())
    return torch.cat(out) if out else torch.zeros(0)


def _retrieval_metrics(emb, tracks, meta, min_gap, device, max_queries=4000,
                       seed=0, chunk=128):
    """Recall@1/@5, mAP, and positive/negative distances, per query.

    A candidate is excluded if it is the query itself or lies within ``min_gap``
    frames of it on the same track, so success requires genuine
    re-identification rather than matching a near-duplicate neighbour.

    Memory note: the gallery here is ~10^5 observations, so materialising a
    ``(chunk, gallery)`` score matrix and sorting it needs hundreds of MB and
    fell over when another job occupied the GPU.  Ranks are therefore obtained
    by **counting** how many gallery entries outrank each positive, rather than
    by a full ``argsort``: average precision only needs the positives' ranks,
    and positives are few per query.  ``topk`` covers Recall@k.  The whole stage
    also falls back to CPU if the device runs out of memory, since it is a
    once-per-method evaluation and not a bottleneck.
    """
    n = emb.shape[0]
    rng = np.random.default_rng(seed)
    ts = np.asarray([m["timestamp"] for m in meta], dtype=np.int64)
    tr = np.asarray(tracks)
    uniq, inv = np.unique(tr, return_inverse=True)
    counts = np.bincount(inv, minlength=uniq.size)
    usable = np.flatnonzero(counts[inv] > 1)
    if usable.size == 0:
        return None
    q = usable if usable.size <= max_queries else rng.choice(usable, max_queries,
                                                             replace=False)
    gap_us = int(min_gap * 100_000)

    def _compute(dev, ch):
        E = emb.to(dev)
        inv_t = torch.from_numpy(inv).to(dev)
        ts_t = torch.from_numpy(ts).to(dev)
        r1, r5, ap, dpos, dneg, kept = [], [], [], [], [], []
        for s0 in range(0, q.size, ch):
            qi = torch.from_numpy(q[s0:s0 + ch]).to(dev)
            sim = E[qi] @ E.t()                             # (m, n)
            same = inv_t[qi].unsqueeze(1) == inv_t.unsqueeze(0)
            close = (ts_t[qi].unsqueeze(1) - ts_t.unsqueeze(0)).abs() < gap_us
            excl = same & close
            excl[torch.arange(qi.shape[0], device=dev), qi] = True
            sim = sim.masked_fill(excl, float("-inf"))
            pos = same & ~excl
            has = pos.any(dim=1)
            if not bool(has.any()):
                continue
            sim, pos, qi = sim[has], pos[has], qi[has]
            valid = torch.isfinite(sim)
            # Recall@k via topk (no full sort)
            top5 = sim.topk(min(5, sim.shape[1]), dim=1).indices
            hit5 = torch.gather(pos, 1, top5)
            r1.append(hit5[:, 0].float().cpu())
            r5.append(hit5.any(dim=1).float().cpu())
            # average precision from the positives' ranks, counted not sorted
            for row in range(sim.shape[0]):
                sp = sim[row][pos[row]]
                if sp.numel() == 0:
                    continue
                svalid = sim[row][valid[row]]
                # rank = 1 + number of candidates scoring strictly higher
                ranks = (svalid.unsqueeze(0) > sp.unsqueeze(1)).sum(dim=1) + 1
                ranks, _ = torch.sort(ranks)
                prec = (torch.arange(1, ranks.numel() + 1, device=dev).float()
                        / ranks.float())
                ap.append(float(prec.mean()))
            d = 1.0 - sim
            dpos.append(torch.where(pos, d, torch.nan).nanmean(dim=1).cpu())
            neg = valid & ~pos
            dneg.append(torch.where(neg, d, torch.nan).nanmean(dim=1).cpu())
            kept.append(qi.cpu())
            del sim, pos, same, close, excl, valid
        return r1, r5, ap, dpos, dneg, kept

    try:
        r1, r5, ap, dpos, dneg, kept = _compute(device, chunk)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print("    (retrieval metrics fell back to CPU: GPU out of memory)",
              flush=True)
        r1, r5, ap, dpos, dneg, kept = _compute("cpu", 64)
    if not r1:
        return None
    return {"query_index": torch.cat(kept).numpy(),
            "recall1": torch.cat(r1).numpy(), "recall5": torch.cat(r5).numpy(),
            "ap": np.asarray(ap, dtype=float),
            "d_pos": torch.cat(dpos).numpy(), "d_neg": torch.cat(dneg).numpy()}


def run(*, seed=0, device=None, out_root="runs", quick=False,
        final=False, allow_dirty=False,
        cache_dir=DEFAULT_CACHE, n_points=256, min_points=20,
        min_track_length=12, min_gap=10, steps=1200, batch=48, lr=1e-3,
        train_frac=0.7, grid_size=12, max_queries=4000, methods=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if quick:
        steps, batch, max_queries, grid_size = 40, 16, 400, 4
    cfg = dict(experiment="waymo_retrieval", seed=seed, device=device,
               dataset="waymo", dataset_version="2.0.1", split="validation",
               category="VEHICLE", n_points_resampled=n_points,
               min_points=min_points, min_track_length=min_track_length,
               min_temporal_gap_frames=min_gap, steps=steps, batch=batch, lr=lr,
               train_frac=train_frac, grid_size=grid_size,
               split_unit="log (no track or scene shared across splits)",
               task="same-object retrieval; track ids used only for labels")
    man = RunManifest("waymo-retrieval", cfg, seed, root=out_root, final=final, allow_dirty=allow_dirty)
    fig_dir = os.path.dirname(man.path("figures", ".keep"))
    man.write()          # provenance first: a later error must not lose it

    data, n_logs = _load_split(cache_dir, min_points, min_track_length,
                               train_frac, seed)
    print(f"[waymo-retrieval] train {len(data['train']['clouds'])} obs / "
          f"{len(set(data['train']['tracks'].tolist()))} tracks in "
          f"{len(data['train']['logs'])} logs | test "
          f"{len(data['test']['clouds'])} obs / "
          f"{len(set(data['test']['tracks'].tolist()))} tracks in "
          f"{len(data['test']['logs'])} logs", flush=True)

    group = Yaw()
    te = data["test"]
    xte = batch_observations(te["clouds"][:1], n_points, device=device)
    s_yaw_all, s_sign_all = [], []
    for s in range(0, len(te["clouds"]), 2048):
        xb = batch_observations(te["clouds"][s:s + 2048], n_points,
                                device=device, seed=seed)
        s_yaw_all.append(yaw_eigengap_normalized(xb).cpu().numpy())
        s_sign_all.append(yaw_sign_moment_normalized(xb).cpu().numpy())
    s_yaw = np.concatenate(s_yaw_all)
    s_sign = np.concatenate(s_sign_all)
    npts = np.asarray([m["n_points"] for m in te["meta"]], dtype=float)
    rng_m = np.asarray([m["range_m"] for m in te["meta"]], dtype=float)

    def build(name):
        if name == "invariant":
            return RetrievalModel("invariant", InvariantPointEncoder().to(device),
                                  group)
        enc = PointEncoder().to(device)
        if name == "no-canon":
            return RetrievalModel("raw", enc, group)
        if name == "augment":
            return RetrievalModel("augment", enc, group)
        if name == "hard-pca":
            return RetrievalModel("canon", enc, group, method=YawPCAHard())
        if name.startswith("relaxed"):
            # name looks like "relaxed-sign(t=0.05)"; splitting on "-" and taking
            # [1] yields "sign(t=0.05)", which is not a valid channel and made
            # both relaxed arms fail to build -- silently dropping the entire
            # "stability by collapse" arm of the comparison.
            ch = name.split("-")[1].split("(")[0]
            t = float(name.split("t=")[1].rstrip(")"))
            return RetrievalModel("canon", enc, group,
                                  method=YawRelaxedFrame(t=t, channel=ch))
        if name.startswith("group-avg"):
            k = int(name.split("=")[1])
            return RetrievalModel("group_avg", enc, group, grid_size=k)
        if name == "coord-group-avg":
            return RetrievalModel("canon", enc, group,
                                  method=YawGroupAveraging(grid_size))
        raise ValueError(name)

    names = methods or ["no-canon", "augment", "hard-pca",
                        "relaxed-sign(t=0.05)", "relaxed-sign(t=0.3)",
                        f"group-avg={grid_size}", "coord-group-avg", "invariant"]
    if quick:
        names = ["no-canon", "hard-pca", "invariant"]

    results, r1_by_method = {}, {}
    for name in names:
        print(f"  [{name}] training ...", flush=True)
        try:
            model = build(name)
        except Exception as e:
            results[name] = {"error": f"build failed: {e!r}"}
            continue
        tr = _train(model, data["train"], device, n_points, steps, batch, lr,
                    min_gap, seed)
        emb = _embed(model, te["clouds"], device, n_points, seed=seed)
        rm = _retrieval_metrics(emb, te["tracks"], te["meta"], min_gap, device,
                                max_queries=max_queries, seed=seed)
        if rm is None:
            results[name] = {"error": "no usable queries"}
            continue
        qi = rm["query_index"][:rm["recall1"].size]
        qs_yaw, qs_sign = s_yaw[qi], s_sign[qi]
        qtracks = te["tracks"][qi]
        near = qs_sign < 0.05
        far = qs_sign > 0.2
        entry = {
            "n_parameters": count_parameters(model),
            "n_group_evals": model.n_group_evals,
            **tr,
            "n_queries": int(rm["recall1"].size),
            "recall1": float(rm["recall1"].mean()),
            "recall5": float(rm["recall5"].mean()),
            "mAP": float(rm["ap"].mean()),
            "recall1_ci_track_clustered": grouped_bootstrap_ci(
                rm["recall1"], qtracks, n_boot=400, seed=seed),
            "d_pos_mean": float(np.nanmean(rm["d_pos"])),
            "d_neg_mean": float(np.nanmean(rm["d_neg"])),
            "margin": float(np.nanmean(rm["d_neg"]) - np.nanmean(rm["d_pos"])),
            # the §8 headline
            "recall1_near_sigma_sign": (float(rm["recall1"][near].mean())
                                        if near.any() else float("nan")),
            "recall1_far_sigma_sign": (float(rm["recall1"][far].mean())
                                       if far.any() else float("nan")),
            "n_near_sigma": int(near.sum()), "n_far_sigma": int(far.sum()),
            # §14: the near region split by WHICH channel is close, because
            # the two strata are populated very differently and a single
            # "near Sigma" bucket would blend them.
            "channel_decomposition": _channel_decomposition(
                rm["recall1"], qs_yaw, qs_sign),
            "recall1_bins_s_sign": conditioned_bins(qs_sign, rm["recall1"],
                                                    n_bins=8, mode="log",
                                                    quantiles=(0.5,)),
            "recall1_bins_s_yaw": conditioned_bins(qs_yaw, rm["recall1"],
                                                   n_bins=8, mode="log",
                                                   quantiles=(0.5,)),
            "stratified_by_n_points": stratified_spearman(
                qs_sign, rm["recall1"], npts[qi], n_strata=4),
            "recall1_by_points": conditioned_bins(npts[qi], rm["recall1"],
                                                 n_bins=4, mode="quantile",
                                                 quantiles=(0.5,)),
            "recall1_by_range": conditioned_bins(rng_m[qi], rm["recall1"],
                                                n_bins=4, mode="quantile",
                                                quantiles=(0.5,)),
        }
        results[name] = entry
        r1_by_method[name] = (rm["recall1"], qi)
        print(f"    R@1 {entry['recall1']:.4f} R@5 {entry['recall5']:.4f} "
              f"mAP {entry['mAP']:.4f} | near-Sigma {entry['recall1_near_sigma_sign']:.4f} "
              f"far {entry['recall1_far_sigma_sign']:.4f}", flush=True)

    # ---- §15: is the relaxation's task penalty CONCENTRATED? -----------
    # Delta_task(B) = R@1_relaxed(B) - R@1_hard(B) across degeneracy bins.  If
    # relaxation merely costs accuracy uniformly, this is flat; if the cost is
    # the price of the collapse, it deepens exactly where the frame collapses.
    localisation = {}
    base_name = "hard-pca" if "hard-pca" in r1_by_method else None
    if base_name:
        b_r1, b_qi = r1_by_method[base_name]
        for name, (r1, qi) in r1_by_method.items():
            if name == base_name:
                continue
            m = min(r1.size, b_r1.size)
            if not np.array_equal(qi[:m], b_qi[:m]):
                continue
            delta = r1[:m] - b_r1[:m]
            qs = s_sign[qi[:m]]
            qy = s_yaw[qi[:m]]
            localisation[name] = {
                "delta_task_bins_s_sign": conditioned_bins(
                    qs, delta, n_bins=8, mode="log", quantiles=(0.5,)),
                "delta_task_bins_s_yaw": conditioned_bins(
                    qy, delta, n_bins=8, mode="log", quantiles=(0.5,)),
                "delta_task_near_s_sign": float(delta[qs < 0.05].mean())
                if (qs < 0.05).any() else float("nan"),
                "delta_task_far_s_sign": float(delta[qs > 0.2].mean())
                if (qs > 0.2).any() else float("nan"),
                "spearman(delta_task, s_sign)": spearman_ci(
                    qs, delta, n_boot=300, seed=seed),
            }
        results["_task_penalty_localisation"] = localisation

    # ---- §15: connect geometric collapse to information loss -----------
    # For each relaxed method, sigma_min of the frame against whether that
    # query was retrieved correctly.  This links the collapse directly to the
    # lost information rather than inferring the link.
    collapse = {}
    for name in list(r1_by_method):
        if "relaxed" not in name:
            continue
        try:
            mdl = build(name)
        except Exception:
            continue
        meth = mdl.method
        smins = []
        with torch.no_grad():
            for s0 in range(0, len(te["clouds"]), 512):
                xb = batch_observations(te["clouds"][s0:s0 + 512], n_points,
                                        device=device, seed=seed)
                o = meth(xb)
                from ..metrics import frame_rigidity
                smins.append(frame_rigidity(o.frame)["sigma_min"].cpu().numpy())
        sm = np.concatenate(smins)
        r1, qi = r1_by_method[name]
        smq = sm[qi[:r1.size]]
        collapse[name] = {
            "recall1_when_collapsed": float(r1[smq < 0.1].mean())
            if (smq < 0.1).any() else float("nan"),
            "recall1_when_rigid": float(r1[smq > 0.9].mean())
            if (smq > 0.9).any() else float("nan"),
            "n_collapsed": int((smq < 0.1).sum()),
            "n_rigid": int((smq > 0.9).sum()),
            "recall1_bins_sigma_min": conditioned_bins(
                smq, r1, n_bins=6, mode="quantile", quantiles=(0.5,)),
            "spearman(sigma_min, correct)": spearman_ci(smq, r1, n_boot=300,
                                                        seed=seed),
        }
    if collapse:
        results["_collapse_vs_retrieval"] = collapse

    # paired comparisons on the SAME queries (plan §20)
    paired = {}
    base = "hard-pca" if "hard-pca" in r1_by_method else next(iter(r1_by_method), None)
    if base:
        b_r1, b_qi = r1_by_method[base]
        for name, (r1, qi) in r1_by_method.items():
            if name == base:
                continue
            m = min(r1.size, b_r1.size)
            if np.array_equal(qi[:m], b_qi[:m]):
                paired[f"{name} - {base}"] = paired_bootstrap_ci(
                    r1[:m], b_r1[:m], n_boot=600, seed=seed)
    results["_paired_vs_" + str(base)] = paired

    man.save_json({"data": {"n_logs": n_logs,
                            "n_train_obs": len(data["train"]["clouds"]),
                            "n_test_obs": len(te["clouds"]),
                            "n_test_tracks": int(len(set(te["tracks"].tolist())))},
                   "methods": results}, "waymo_retrieval.json")

    ok = {k: v for k, v in results.items()
          if not k.startswith("_") and "error" not in v}
    if ok:
        report.plot_pareto_families(
            [{"family": ("invariant" if k == "invariant" else
                         "averaging" if "avg" in k else
                         "relaxed" if "relaxed" in k else
                         "hard" if "pca" in k else "none"),
              "label": k, "sensitivity_p95": max(v["n_group_evals"], 1),
              "task": v["recall1"]} for k, v in ok.items()],
            os.path.join(fig_dir, "fig6_retrieval_vs_compute.png"),
            x_key="sensitivity_p95", y_key="task",
            x_label="group evaluations per forward (compute)",
            y_label="Recall@1",
            title="Identity preservation vs compute (evaluated configurations)")

    rows = ["| method | R@1 | R@1 CI (track-clustered) | R@5 | mAP | "
            "R@1 near $\\Sigma$ | R@1 far $\\Sigma$ | margin | group evals |",
            "|---" * 9 + "|"]
    for k, v in ok.items():
        ci = v["recall1_ci_track_clustered"]["ci95"]
        rows.append(f"| {k} | {v['recall1']:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] | "
                    f"{v['recall5']:.4f} | {v['mAP']:.4f} | "
                    f"{v['recall1_near_sigma_sign']:.4f} | "
                    f"{v['recall1_far_sigma_sign']:.4f} | {v['margin']:.4f} | "
                    f"{v['n_group_evals']} |")
    pr_rows = ["| comparison | R@1 difference | CI95 | bootstrap p |",
               "|---|---|---|---|"]
    for k, v in paired.items():
        pr_rows.append(f"| {k} | {v['diff']:+.4f} | "
                       f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | "
                       f"{v['p_bootstrap']:.3f} |")

    ch_rows = ["| method | near eigengap only | near sign only | near both | "
               "far from both |", "|---|---|---|---|---|"]
    for k, v in ok.items():
        cd = v.get("channel_decomposition", {})
        if not cd:
            continue
        cells = []
        for reg in ("near_eigengap_only", "near_sign_only", "near_both",
                    "far_from_both"):
            c = cd.get(reg, {})
            mark = "" if c.get("sufficient_sample") else " *"
            cells.append(f"{c.get('recall1', float('nan')):.4f} "
                         f"(n={c.get('n', 0)}){mark}")
        ch_rows.append(f"| {k} | " + " | ".join(cells) + " |")

    loc = results.get("_task_penalty_localisation", {})
    loc_rows = ["| method | $\\Delta$R@1 near sign stratum | "
                "$\\Delta$R@1 far from it | $\\rho(\\Delta$R@1$, s_{sign})$ |",
                "|---|---|---|---|"]
    for k, v in loc.items():
        loc_rows.append(
            f"| {k} | {v['delta_task_near_s_sign']:+.4f} | "
            f"{v['delta_task_far_s_sign']:+.4f} | "
            f"{v['spearman(delta_task, s_sign)']['spearman']:+.3f} |")

    col = results.get("_collapse_vs_retrieval", {})
    col_rows = ["| method | R@1 when collapsed ($\\sigma_{min}<0.1$) | "
                "R@1 when rigid ($\\sigma_{min}>0.9$) | n collapsed | n rigid |",
                "|---|---|---|---|---|"]
    for k, v in col.items():
        col_rows.append(
            f"| {k} | {v['recall1_when_collapsed']:.4f} | "
            f"{v['recall1_when_rigid']:.4f} | {v['n_collapsed']} | "
            f"{v['n_rigid']} |")

    body = (
        f"Same-object retrieval on {len(te['clouds']):,} held-out observations "
        f"({results.get('_data', {})}) from "
        f"{len(data['test']['logs'])} logs, **split by log** so no track or scene "
        f"is shared with training. Query and positive are at least {min_gap} "
        f"frames ({min_gap/10:.1f} s) apart, so success requires "
        f"re-identification rather than matching a near-duplicate neighbouring "
        f"frame. Track ids are used only for labels and splits.\n\n"
        "Near/far $\\Sigma$ uses the **sign** channel, which A1 identified as "
        "the stratum real vehicles actually approach.\n\n" + "\n".join(rows) +
        ("\n\n### Paired comparisons on identical queries (plan §20)\n\n"
         + "\n".join(pr_rows) if paired else "") +
        "\n\n### Near region split by channel (§14)\n\n"
        "Vehicles sit near the sign stratum far more often than near the "
        "eigengap stratum, so a single 'near $\\Sigma$' bucket would average a "
        "populated region with a nearly empty one. Cells marked `*` have fewer "
        "than 30 queries and should not be read as solid.\n\n"
        + "\n".join(ch_rows) +
        ("\n\n### Is the relaxation penalty concentrated? (§15)\n\n"
         "$\\Delta$R@1 is measured against the hard selector on identical "
         "queries. A uniform accuracy cost would be flat across degeneracy; a "
         "cost that is the price of collapse deepens where the frame "
         "collapses.\n\n" + "\n".join(loc_rows) if len(loc_rows) > 2 else "")
        + ("\n\n### Geometric collapse against information loss (§15)\n\n"
           "$\\sigma_{min}$ of the relaxed frame on each query, against whether "
           "that query was retrieved correctly. This links the collapse "
           "directly to the lost information rather than inferring the "
           "link.\n\n" + "\n".join(col_rows) if len(col_rows) > 2 else "")
        + "\n\n### What to read from this\n\n"
        "The question is not which method wins overall but whether stability is "
        "bought with identity: a relaxed frame with a large cutoff, and "
        "coordinate group averaging, should show the largest drop in Recall@1 "
        "because they discard the horizontal structure that distinguishes one "
        "vehicle from another.")
    report.write_markdown(man.path("REPORT.md"),
                          "Experiment A4 - Waymo same-object retrieval",
                          [("Results", body)])
    man.write()
    print(f"[waymo-retrieval] wrote {man.dir}")
    print("\n".join(rows))
    return man.dir
