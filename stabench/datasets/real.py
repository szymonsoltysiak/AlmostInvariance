"""Real-dataset loaders and download helpers (Phases 3-5).

Downloads are explicit and gated behind ``prepare_*`` functions so that, per the
plan, no large download happens until the core deliverables pass their tests.
"""
from __future__ import annotations

import os
import urllib.request
import zipfile

import numpy as np
import torch

DATA_ROOT = os.environ.get("STABENCH_DATA", "data")

# The canonical Stanford host is frequently offline; use a stable HF mirror.
MODELNET40_URL = ("https://huggingface.co/datasets/Msun/modelnet40/resolve/main/"
                  "modelnet40_ply_hdf5_2048.zip")


def _download(url, dst, chunk=1 << 20):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        return dst
    print(f"Downloading {url} -> {dst} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp = dst + ".part"
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            buf = r.read(chunk)
            if not buf:
                break
            f.write(buf)
            done += len(buf)
            if total:
                print(f"\r  {done/1e6:.0f}/{total/1e6:.0f} MB", end="", flush=True)
    print()
    os.replace(tmp, dst)
    return dst


def prepare_modelnet40(root=DATA_ROOT):
    """Download + extract ModelNet40 (point-cloud HDF5, ~435 MB)."""
    target = os.path.join(root, "modelnet40_ply_hdf5_2048")
    if os.path.isdir(target):
        return target
    zip_path = _download(MODELNET40_URL, os.path.join(root, "modelnet40.zip"))
    print("Extracting ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(root)
    try:
        os.remove(zip_path)          # reclaim ~416 MB
    except OSError:
        pass
    return target


def load_modelnet40(split="test", root=DATA_ROOT, max_examples=None):
    """Return ``(points (M,N,3), labels (M,))`` for a split. Requires h5py."""
    import h5py
    base = os.path.join(root, "modelnet40_ply_hdf5_2048")
    if not os.path.isdir(base):
        raise FileNotFoundError(
            "ModelNet40 not found. Run: "
            "python -m stabench.run prepare --dataset modelnet40")
    files = [l.strip() for l in open(os.path.join(base, f"{split}_files.txt"))]
    pts, lbls = [], []
    for f in files:
        fp = f if os.path.isabs(f) else os.path.join(base, os.path.basename(f))
        with h5py.File(fp, "r") as h:
            pts.append(h["data"][:])
            lbls.append(h["label"][:])
    P = np.concatenate(pts, 0)
    L = np.concatenate(lbls, 0).reshape(-1)
    if max_examples:
        P, L = P[:max_examples], L[:max_examples]
    return torch.tensor(P, dtype=torch.float32), torch.tensor(L, dtype=torch.long)


# --- Phase 5: molecular (MD17) ---------------------------------------------
# MD17 (Chmiela et al.) is directly downloadable; rMD17 lives on Figshare which
# is often network-blocked, so MD17 is the default molecular benchmark here.
MD17_MOLECULES = ("aspirin", "benzene", "ethanol", "malonaldehyde",
                  "naphthalene", "salicylic", "toluene", "uracil")
MD17_URL = "https://quantum-machine.org/gdml/data/npz/md17_{molecule}.npz"

MOLECULAR_INFO = (
    "MD17 molecular trajectories (auto-downloadable).\n"
    "Fetch with:  python -m stabench.run prepare --dataset md17 --molecule aspirin\n"
    f"Available molecules: {', '.join(MD17_MOLECULES)}")


def prepare_md17(molecule="aspirin", root=DATA_ROOT):
    """Download an MD17 molecule trajectory (~50-400 MB) to $STABENCH_DATA/md17/."""
    dst = os.path.join(root, "md17", f"md17_{molecule}.npz")
    return _download(MD17_URL.format(molecule=molecule), dst)


def load_molecular(molecule="aspirin", root=DATA_ROOT, max_examples=2000):
    """Load an MD17/rMD17 trajectory. Returns ``(R, E, F, Z)`` tensors.

    Accepts both the MD17 (``R/E/F/z``) and rMD17 (``coords/energies/forces/
    nuclear_charges``) key schemes.
    """
    md17 = os.path.join(root, "md17", f"md17_{molecule}.npz")
    rmd17 = os.path.join(root, "rmd17", f"rmd17_{molecule}.npz")
    path = md17 if os.path.exists(md17) else rmd17
    if not os.path.exists(path):
        raise FileNotFoundError(MOLECULAR_INFO)
    d = np.load(path, allow_pickle=True)
    keys = set(d.keys())
    R = d["R"] if "R" in keys else d["coords"]
    E = d["E"] if "E" in keys else d["energies"]
    F = d["F"] if "F" in keys else d["forces"]
    Z = d["z"] if "z" in keys else d["nuclear_charges"]
    R, E, F = R[:max_examples], E[:max_examples], F[:max_examples]
    return (torch.tensor(np.asarray(R), dtype=torch.float32),
            torch.tensor(np.asarray(E), dtype=torch.float32),
            torch.tensor(np.asarray(F), dtype=torch.float32),
            torch.tensor(np.asarray(Z), dtype=torch.long))
