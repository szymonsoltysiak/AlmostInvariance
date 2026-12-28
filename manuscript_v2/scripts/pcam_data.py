"""PatchCamelyon splits for the v3 validation, cached as uint8 + fp64 scores + orbit hashes.

Splits (all class-balanced, selection seed 0, fixed across training seeds):
  train : full balanced PCam train split
  val   : 8,000 balanced patches of the PCam *valid* split (threshold calibration ONLY)
  test  : full balanced PCam test split = 32,754 patches.  NOTE: this is a reused
          benchmark test set from the baseline study, which is why every threshold
          is locked on ``val`` before ``test`` is touched and a single primary
          endpoint is pre-specified.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mafw  # noqa: E402

RAW = os.path.join(mafw.REPO, "data", "pcam")
CACHE = os.path.join(mafw.REPO, "data", "pcam_v3")
BASE = "camelyonpatch_level_2_split"
SIZES = {"train": None, "val": 8000, "test": None}
SRC = {"train": "train", "val": "valid", "test": "test"}


def _select(y, max_examples, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(y.shape[0])
    pos, neg = idx[y == 1], idx[y == 0]
    k = min(len(pos), len(neg))
    if max_examples:
        k = min(k, max_examples // 2)
    return np.sort(np.concatenate([rng.choice(pos, k, replace=False),
                                   rng.choice(neg, k, replace=False)]))


def build(split: str, device="cuda"):
    import h5py
    os.makedirs(CACHE, exist_ok=True)
    src = SRC[split]
    with h5py.File(os.path.join(RAW, f"{BASE}_{src}_y.h5"), "r") as f:
        y_all = np.asarray(f["y"]).reshape(-1).astype(np.int64)
    idx = _select(y_all, SIZES[split])
    with h5py.File(os.path.join(RAW, f"{BASE}_{src}_x.h5"), "r") as f:
        x = np.asarray(f["x"][idx])                       # (N,96,96,3) uint8
    y = y_all[idx]
    np.save(os.path.join(CACHE, f"{split}_x.npy"), x)
    scores = []
    for s in range(0, x.shape[0], 2048):
        xb = torch.from_numpy(x[s:s + 2048]).to(device).permute(0, 3, 1, 2).float().div_(255.0)
        scores.append(mafw.c4_scores(xb).cpu())
    scores = torch.cat(scores).numpy()
    from concurrent.futures import ProcessPoolExecutor
    chunks = np.array_split(np.arange(x.shape[0]), 16)
    with ProcessPoolExecutor(8) as ex:
        u = np.concatenate(list(ex.map(_hash_chunk, [(split, c[0], c[-1] + 1) for c in chunks])))
        u2 = np.concatenate(list(ex.map(_hash_chunk, [(split, c[0], c[-1] + 1, b"second")
                                                       for c in chunks])))
    np.savez(os.path.join(CACHE, f"{split}_meta.npz"), y=y, src_index=idx, scores=scores,
             u=u, u2=u2)
    return {"split": split, "n": int(y.shape[0]), "pos_frac": float(y.mean()),
            "split_hash": mafw.array_hash(idx), "label_hash": mafw.array_hash(y)}


def _hash_chunk(args):
    split, a, b, *salt = args
    x = np.load(os.path.join(CACHE, f"{split}_x.npy"), mmap_mode="r")[a:b]
    return mafw.orbit_hash_batch(x, salt[0] if salt else b"")


def load(split: str, mmap=True):
    x = np.load(os.path.join(CACHE, f"{split}_x.npy"), mmap_mode="r" if mmap else None)
    m = dict(np.load(os.path.join(CACHE, f"{split}_meta.npz")))
    return x, m


def to_float(xb_uint8_nhwc: torch.Tensor) -> torch.Tensor:
    return xb_uint8_nhwc.permute(0, 3, 1, 2).float().div_(255.0)


if __name__ == "__main__":
    info = {}
    for sp in sys.argv[1:] or ["val", "test", "train"]:
        info[sp] = build(sp)
        print(info[sp], flush=True)
    path = os.path.join(mafw.LOG_DIR, "pcam_splits.json")
    old = {}
    if os.path.exists(path):
        import json
        old = json.load(open(path))
    old.update(info)
    old["note"] = ("test = reused benchmark test split of the baseline study (32,754 balanced "
                   "patches); thresholds are solved on val only and locked before test.")
    mafw.dump_json(old, path)
