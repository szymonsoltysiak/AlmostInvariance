"""PatchCamelyon (PCam) loader -- Experiment C (plan §18).

PCam (Veeling et al. 2018, the rotation-equivariant-CNN paper) is 327,680
96x96 RGB histopathology patches from lymph node sections, labelled for the
presence of metastatic tissue.  It is the right dataset for the optional image
experiment because the task is **naturally rotation-symmetric**: a tissue
section has no canonical up, so a patch and its rotation carry the same label.
Any orientation canonicalizer must therefore invent an orientation from image
structure, and the plan asks what happens where that structure is isotropic.

Official Zenodo record 2546921 (gzipped HDF5, ~8 GB total).

Labels live in a separate file from the images; both are HDF5 with a single
dataset each (``x`` of shape (N,96,96,3) uint8, ``y`` of shape (N,1,1,1)).
"""
from __future__ import annotations

import gzip
import os
import shutil

import numpy as np
import torch

DATA_ROOT = os.environ.get("STABENCH_DATA", "data")
PCAM_DIR = os.path.join(DATA_ROOT, "pcam")
ZENODO_RECORD = "2546921"
BASE = "camelyonpatch_level_2_split"
SPLITS = ("train", "valid", "test")
URL = ("https://zenodo.org/api/records/" + ZENODO_RECORD + "/files/{name}/content")


def _paths(split):
    return (os.path.join(PCAM_DIR, f"{BASE}_{split}_x.h5"),
            os.path.join(PCAM_DIR, f"{BASE}_{split}_y.h5"))


def prepare_pcam(splits=SPLITS, root=PCAM_DIR, keep_gz=False):
    """Decompress the downloaded ``.h5.gz`` files in place; report what is ready.

    Downloading is left to the Makefile so a multi-GB transfer is never an
    implicit side effect of running an experiment.
    """
    ready, missing = [], []
    for split in splits:
        for kind in ("x", "y"):
            h5 = os.path.join(root, f"{BASE}_{split}_{kind}.h5")
            gz = h5 + ".gz"
            if os.path.exists(h5):
                continue
            if not os.path.exists(gz):
                missing.append(os.path.basename(gz))
                continue
            with gzip.open(gz, "rb") as fi, open(h5 + ".part", "wb") as fo:
                shutil.copyfileobj(fi, fo, length=1 << 22)
            os.replace(h5 + ".part", h5)
            if not keep_gz:
                os.remove(gz)
        if all(os.path.exists(p) for p in _paths(split)):
            ready.append(split)
    if missing:
        raise FileNotFoundError(
            "PCam files missing: " + ", ".join(sorted(set(missing))) +
            f"\nDownload them from Zenodo record {ZENODO_RECORD}, e.g.\n"
            f"  curl -L -o {root}/<name> '{URL.format(name='<name>')}'\n"
            f"or run:  make pcam-data")
    return ready


def load_pcam(split="valid", root=PCAM_DIR, max_examples=None, seed=0,
              balanced=True):
    """Return ``(images (N,3,96,96) float32 in [0,1], labels (N,) long)``.

    ``balanced`` subsamples to equal class counts.  PCam is roughly balanced
    already, but an exactly balanced evaluation set means accuracy and AUROC are
    directly comparable across the degeneracy strata, where class composition
    could otherwise drift and be mistaken for a performance effect.
    """
    import h5py
    xp, yp = _paths(split)
    if not (os.path.exists(xp) and os.path.exists(yp)):
        prepare_pcam((split,), root=root)
    with h5py.File(yp, "r") as f:
        y = np.asarray(f["y"]).reshape(-1).astype(np.int64)
    n_total = y.shape[0]
    rng = np.random.default_rng(seed)
    idx = np.arange(n_total)
    if balanced:
        pos, neg = idx[y == 1], idx[y == 0]
        k = min(len(pos), len(neg))
        if max_examples:
            k = min(k, max_examples // 2)
        idx = np.concatenate([rng.choice(pos, k, replace=False),
                             rng.choice(neg, k, replace=False)])
    elif max_examples and n_total > max_examples:
        idx = rng.choice(n_total, max_examples, replace=False)
    idx = np.sort(idx)
    with h5py.File(xp, "r") as f:
        x = np.asarray(f["x"][idx])                     # (n,96,96,3) uint8
    imgs = torch.from_numpy(x).permute(0, 3, 1, 2).float().div_(255.0)
    return imgs, torch.from_numpy(y[idx])


def pcam_info(root=PCAM_DIR):
    """What is present on disk, for the manifest."""
    out = {}
    for split in SPLITS:
        xp, yp = _paths(split)
        out[split] = {
            "images_h5": os.path.exists(xp), "labels_h5": os.path.exists(yp),
            "images_gz": os.path.exists(xp + ".gz"),
        }
        if os.path.exists(yp):
            import h5py
            with h5py.File(yp, "r") as f:
                y = np.asarray(f["y"]).reshape(-1)
            out[split]["n"] = int(y.size)
            out[split]["positive_fraction"] = float((y == 1).mean())
    return out
