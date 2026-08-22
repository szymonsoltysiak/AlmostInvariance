"""JetClass particle-cloud loader -- Experiment D (plan §19).

JetClass (Qu, Li & Qian 2022; Zenodo record 6619768) is 100M simulated LHC jets
in 10 classes.  Each jet is an **unordered set** of particles with per-particle
kinematics, which makes the nuisance group ``S_n`` and the dataset the natural
large-scale test of permutation canonicalization.

Only the 5M-jet validation tarball (7.6 GB) is used here and split internally;
the 100M training set is 152 GB and unnecessary for this question.

Files are ROOT trees, read with ``uproot``.  Per-particle branches used:
``part_pt``, ``part_eta``, ``part_phi``, ``part_energy`` (jagged, one entry per
particle), plus the per-jet label branches ``label_*``.
"""
from __future__ import annotations

import glob
import os
import tarfile

import numpy as np
import torch

DATA_ROOT = os.environ.get("STABENCH_DATA", "data")
JETCLASS_DIR = os.path.join(DATA_ROOT, "jetclass")
ZENODO_RECORD = "6619768"
VAL_TAR = "JetClass_Pythia_val_5M.tar"

# the ten JetClass label branches, in the dataset's own order
LABELS = ("label_QCD", "label_Hbb", "label_Hcc", "label_Hgg", "label_H4q",
          "label_Hqql", "label_Zqq", "label_Wqq", "label_Tbqq", "label_Tbl")
# JetClass stores particle momenta as Cartesian components; transverse momentum
# is derived.  The angular features are given relative to the jet axis
# (``part_deta``/``part_dphi``), which is the standard JetClass input
# representation and is already translation-invariant in the detector plane.
PART_BRANCHES = ("part_px", "part_py", "part_energy", "part_deta", "part_dphi")
JET_BRANCHES = ("jet_nparticles", "jet_pt")


def prepare_jetclass(root=JETCLASS_DIR):
    """Extract the validation tarball if only the archive is present."""
    roots = sorted(glob.glob(os.path.join(root, "**", "*.root"), recursive=True))
    if roots:
        return roots
    tar = os.path.join(root, VAL_TAR)
    if not os.path.exists(tar):
        raise FileNotFoundError(
            f"{tar} not found. Download it from Zenodo record {ZENODO_RECORD}:\n"
            f"  curl -L -o {tar} 'https://zenodo.org/api/records/"
            f"{ZENODO_RECORD}/files/{VAL_TAR}/content'\n"
            f"(7.6 GB) or run:  make jetclass-data")
    with tarfile.open(tar) as t:
        t.extractall(root)
    return sorted(glob.glob(os.path.join(root, "**", "*.root"), recursive=True))


def load_jets(n_jets=20000, n_particles=32, root=JETCLASS_DIR, seed=0,
              max_files=4, binary=True):
    """Load jets as fixed-size particle clouds.

    Returns ``(x (N, n_particles, 4), scores (N, n_particles), y (N,), meta)``
    where the four per-particle features are ``(log pt, eta, phi, log energy)``
    and ``scores`` is the ``pt``-based sorting key the hard canonicalizer uses.

    Jets are truncated or zero-padded to ``n_particles``.  Padding is honest
    here in a way it was not for point clouds: a jet genuinely has a variable
    number of particles, zero-momentum entries are physically meaningless
    *and* carry no weight in any pt-ordered statistic, and the particle count is
    retained so it can be controlled for.

    ``binary`` collapses the ten classes to QCD versus everything else, which is
    enough for a canonicalization diagnostic and avoids a ten-way class-balance
    confound in the degeneracy strata.
    """
    import uproot
    all_files = prepare_jetclass(root)
    if not all_files:
        raise FileNotFoundError(f"no ROOT files under {root}")
    # Each JetClass file holds ONE physics class (the class name is the filename
    # prefix), so taking the first N files would load a single class and the
    # binary label would be constant.  Sample round-robin across classes instead.
    by_class = {}
    for f in all_files:
        cls = os.path.basename(f).rsplit("_", 1)[0]
        by_class.setdefault(cls, []).append(f)
    classes = sorted(by_class)
    # With binary=True the QCD class is half the target, so its file must always
    # be present; otherwise balancing has nothing to balance against and the
    # label collapses to a constant.
    if binary:
        qcd = [c for c in classes if c.startswith("ZJetsToNuNu")]
        classes = qcd + [c for c in classes if c not in qcd]
        max_files = max(max_files, 2)
    files, i = [], 0
    while len(files) < min(max_files, len(all_files)):
        cls = classes[i % len(classes)]
        pool = by_class[cls]
        k = i // len(classes)
        if k < len(pool):
            files.append(pool[k])
        i += 1
        if i > 4 * len(all_files):
            break
    # QCD is one class in ten but half the binary target, so read proportionally
    # more from it; otherwise balancing throws away most of the signal jets.
    per_file = max(1, n_jets // max(len(files), 1)) + 1
    qcd_multiplier = max(1, len(classes) // 2)
    xs, ys, ns = [], [], []
    for fp in files:
        is_qcd = os.path.basename(fp).startswith("ZJetsToNuNu")
        stop = per_file * (qcd_multiplier if is_qcd else 1)
        with uproot.open(fp) as f:
            tree = f["tree"]
            arrs = tree.arrays(list(PART_BRANCHES) + list(JET_BRANCHES)
                               + list(LABELS), entry_stop=stop, library="np")
        px, py = arrs["part_px"], arrs["part_py"]
        en, deta, dphi = arrs["part_energy"], arrs["part_deta"], arrs["part_dphi"]
        m = len(px)
        X = np.zeros((m, n_particles, 4), dtype=np.float32)
        cnt = np.asarray(arrs["jet_nparticles"], dtype=np.int64)[:m]
        for i in range(m):
            pxi = np.asarray(px[i], dtype=np.float32)
            pyi = np.asarray(py[i], dtype=np.float32)
            p = np.sqrt(pxi * pxi + pyi * pyi)              # transverse momentum
            k = min(len(p), n_particles)
            if k == 0:
                continue
            # keep the highest-pt particles when truncating
            order = np.argsort(-p)[:k]
            X[i, :k, 0] = np.log(np.maximum(p[order], 1e-8))
            X[i, :k, 1] = np.asarray(deta[i], dtype=np.float32)[order]
            X[i, :k, 2] = np.asarray(dphi[i], dtype=np.float32)[order]
            X[i, :k, 3] = np.log(np.maximum(
                np.asarray(en[i], dtype=np.float32)[order], 1e-8))
        lab = np.stack([np.asarray(arrs[l][:m]).astype(np.int64) for l in LABELS], 1)
        y = lab.argmax(axis=1)
        xs.append(X)
        ys.append(y)
        ns.append(cnt)
    X = np.concatenate(xs)
    y = np.concatenate(ys)
    cnt = np.concatenate(ns)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(X.shape[0])
    X, y, cnt = X[perm], y[perm], cnt[perm]
    if binary:
        # QCD (label_QCD) versus everything else.  Only 1 of the 10 JetClass
        # classes is QCD, so the raw binary split is ~90/10; it is balanced here
        # so that accuracy and AUROC stay comparable across the degeneracy
        # strata, where a drifting class mix could otherwise be mistaken for a
        # performance effect.
        y = (y != 0).astype(np.int64)
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        k = min(len(pos), len(neg))
        if k > 0:
            keep = np.sort(np.concatenate([
                rng.choice(pos, k, replace=False),
                rng.choice(neg, k, replace=False)]))
            X, y, cnt = X[keep], y[keep], cnt[keep]
    X, y, cnt = X[:n_jets], y[:n_jets], cnt[:n_jets]
    if binary and X.shape[0] > 0:
        frac = float((y == 1).mean())
        if not 0.3 < frac < 0.7:
            print(f"[jetclass] WARNING: binary label fraction {frac:.3f} is far "
                  f"from balanced -- increase max_files so more classes are read")
    x = torch.from_numpy(X)
    return (x, x[..., 0].clone(), torch.from_numpy(y),
            {"n_particles_true": torch.from_numpy(cnt),
             "n_files": len(files),
             "classes_sampled": sorted({os.path.basename(f).rsplit("_", 1)[0]
                                        for f in files}),
             "binary": binary,
             "features": ["log_pt", "deta", "dphi", "log_energy"]})


def jetclass_info(root=JETCLASS_DIR):
    roots = sorted(glob.glob(os.path.join(root, "**", "*.root"), recursive=True))
    tar = os.path.join(root, VAL_TAR)
    return {"n_root_files": len(roots),
            "tar_present": os.path.exists(tar),
            "tar_gb": (round(os.path.getsize(tar) / 1e9, 2)
                       if os.path.exists(tar) else None)}
