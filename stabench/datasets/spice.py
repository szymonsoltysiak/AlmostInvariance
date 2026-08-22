"""SPICE 2.0.1 molecular dataset (plan Experiment B).

SPICE (Eastman et al., *Sci. Data* 2023; SPICE 2 in *JCTC* 2024) is a broad
DFT (wB97M-D3BJ/def2-TZVPPD) conformational dataset: ~1.1M conformations of
~110k distinct molecules spanning drug-like molecules, dipeptides, solvated
amino acids, monomers, dimers, ion pairs and PubChem compounds, each with
energies **and forces**.  The plan (§11) prefers it over MD17 precisely because
MD17-aspirin was shown (`phase5_molecular`) to carry too little mass near the
PCA singular set for a degeneracy-conditioned analysis to say anything.

Official HDF5: Zenodo record 10975225, ``SPICE-2.0.1.hdf5`` (37.5 GB), which is
the DOI the upstream ``openmm/spice-dataset`` README points to.

Schema (one HDF5 group per molecule)
------------------------------------
``atomic_numbers`` (n,) · ``conformations`` (c, n, 3) bohr ·
``dft_total_energy`` (c,) hartree · ``dft_total_gradient`` (c, n, 3) hartree/bohr ·
``formation_energy`` (c,) hartree · ``smiles`` (1,) · ``subset`` (1,) ·
plus MBIS charges/dipoles and SCF multipoles (unused here).

Two properties of this layout matter for the plan:

* the per-molecule grouping gives **leakage-free molecule-level splits** for
  free (§11: "Avoid leakage between highly related conformations"), and
* ``subset`` gives **naturally occurring subpopulations** rather than synthetic
  mixtures, which is exactly what §17 asks for.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import torch

DATA_ROOT = os.environ.get("STABENCH_DATA", "data")
SPICE_FILE = os.path.join(DATA_ROOT, "spice", "SPICE-2.0.1.hdf5")
SPICE_TEST_FILE = os.path.join(DATA_ROOT, "spice", "SPICE-test.hdf5")
SPICE_ZENODO_RECORD = "10975225"
SPICE_URL = (f"https://zenodo.org/api/records/{SPICE_ZENODO_RECORD}"
             f"/files/SPICE-2.0.1.hdf5/content")
SPICE_VERSION = "2.0.1"

# --- units ------------------------------------------------------------------
# Stored in atomic units; converted once, on load, to Angstrom / kcal-mol.
BOHR_TO_ANG = 0.529177210903
HARTREE_TO_KCAL = 627.5094740631
# forces = -gradient;  hartree/bohr -> kcal/mol/Angstrom
GRAD_TO_FORCE = HARTREE_TO_KCAL / BOHR_TO_ANG      # 1185.821...

UNITS = {"positions": "angstrom", "energy": "kcal/mol", "forces": "kcal/mol/angstrom"}


def prepare_spice(root=DATA_ROOT, test_set=False):
    """Report the SPICE download location, with instructions if absent.

    The 37.5 GB main file is downloaded out-of-band (see ``Makefile``); this
    function only validates presence so experiment code fails with a clear
    message instead of a stack trace.
    """
    path = SPICE_TEST_FILE if test_set else SPICE_FILE
    if os.path.exists(path):
        return path
    raise FileNotFoundError(
        f"SPICE not found at {path}.\n"
        f"Download with:\n"
        f"  mkdir -p {os.path.dirname(path)}\n"
        f"  curl -L -o {path} '{SPICE_URL}'\n"
        f"(37.5 GB; Zenodo record {SPICE_ZENODO_RECORD}. "
        f"The 26 MB 'SPICE Test Set 1' from Zenodo record 19633352 works as a "
        f"drop-in fixture for smoke tests.)")


def _decode(v):
    """HDF5 object scalars come back as bytes or 0-d arrays."""
    v = np.asarray(v).reshape(-1)[0]
    return v.decode() if isinstance(v, bytes) else str(v)


# --- index ------------------------------------------------------------------


def build_index(path=None, cache_path=None, verbose=True) -> dict:
    """Scan the HDF5 **metadata only** and cache a per-molecule index.

    Reads shapes/attrs rather than coordinate arrays, so indexing 37 GB costs
    minutes and no meaningful memory.  The cache makes every later phase start
    instantly, satisfying the plan's "cache processed crops so subsequent
    experiments do not repeatedly decode the entire dataset" requirement (§4.1,
    applied here to molecules).

    Returns ``{"molecules": [ {...}, ... ], "path": ..., "version": ...}``.
    """
    import h5py
    path = path or SPICE_FILE
    if not os.path.exists(path):
        prepare_spice()
    cache_path = cache_path or (os.path.splitext(path)[0] + ".index.json")
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            return json.load(f)

    mols = []
    skipped = []
    with h5py.File(path, "r") as h:
        keys = list(h.keys())
        for i, k in enumerate(keys):
            g = h[k]
            # SPICE 2.0.1 contains a small number of malformed records (e.g.
            # '54X VAL' has conformations of shape (0,)).  They are skipped and
            # COUNTED -- silently dropping data would misstate the dataset size.
            if "conformations" not in g:
                skipped.append({"key": k, "reason": "no conformations"})
                continue
            shape = g["conformations"].shape
            if len(shape) != 3 or shape[0] == 0 or shape[1] == 0:
                skipped.append({"key": k, "reason": f"bad shape {tuple(shape)}"})
                continue
            if "dft_total_gradient" not in g:
                skipped.append({"key": k, "reason": "no forces"})
                continue
            z = np.asarray(g["atomic_numbers"][:])
            c, n = shape[0], shape[1]
            mols.append({
                "key": k,
                "subset": _decode(g["subset"][:]) if "subset" in g else "unknown",
                "smiles": _decode(g["smiles"][:]) if "smiles" in g else "",
                "n_atoms": int(n),
                "n_conformers": int(c),
                "elements": sorted(int(e) for e in np.unique(z)),
                "has_forces": "dft_total_gradient" in g,
                "has_formation_energy": "formation_energy" in g,
            })
            if verbose and (i + 1) % 20000 == 0:
                print(f"  indexed {i+1}/{len(keys)} molecules", flush=True)
    index = {"path": path, "version": SPICE_VERSION, "n_molecules": len(mols),
             "n_conformers": int(sum(m["n_conformers"] for m in mols)),
             "n_groups_in_file": len(keys),
             "n_skipped": len(skipped), "skipped": skipped[:100],
             "molecules": mols}
    with open(cache_path, "w") as f:
        json.dump(index, f)
    if verbose:
        print(f"[spice] indexed {index['n_molecules']} molecules / "
              f"{index['n_conformers']} conformers "
              f"({index['n_skipped']} malformed groups skipped) -> {cache_path}")
    return index


# --- splits -----------------------------------------------------------------


def molecule_split(index, seed: int = 0, fractions=(0.8, 0.1, 0.1)) -> dict:
    """Deterministic **molecule-level** split (plan §11).

    The split is a hash of ``(seed, molecule key)``, not a shuffle, so it is
    reproducible without storing an ordering and stable when the index grows.
    Conformers of one molecule never straddle splits, which is what prevents the
    leakage the plan warns about: two conformers of the same molecule are far
    more similar to each other than two random molecules, so a conformer-level
    split would make the test set nearly a copy of the training set.

    Returns ``{"train": [keys], "val": [...], "test": [...]}``.
    """
    assert abs(sum(fractions) - 1.0) < 1e-6, fractions
    f_tr, f_va, _ = fractions
    out = {"train": [], "val": [], "test": []}
    for m in index["molecules"]:
        h = hashlib.sha256(f"{seed}:{m['key']}".encode()).digest()
        u = int.from_bytes(h[:8], "big") / 2 ** 64
        out["train" if u < f_tr else ("val" if u < f_tr + f_va else "test")].append(m["key"])
    return out


def subset_counts(index) -> dict:
    """Conformer counts per SPICE ``subset`` -- the natural subpopulations (§17)."""
    counts = {}
    for m in index["molecules"]:
        c = counts.setdefault(m["subset"], {"n_molecules": 0, "n_conformers": 0})
        c["n_molecules"] += 1
        c["n_conformers"] += m["n_conformers"]
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]["n_conformers"]))


# --- loading ----------------------------------------------------------------


def load_molecules(keys, path=None, max_conformers_per_molecule=None,
                   energy_target="formation", center=True, seed: int = 0):
    """Load conformers for the given molecule ``keys``.

    Returns a list of per-molecule dicts, each with **uniform atom count**::

        {"key", "subset", "smiles", "Z" (n,), "R" (c,n,3) A,
         "E" (c,) kcal/mol, "F" (c,n,3) kcal/mol/A, "conf_index" (c,)}

    Molecules are kept as separate records rather than one padded tensor: atom
    counts vary across SPICE (2 to >100), and zero-padding a point cloud would
    corrupt every covariance-based degeneracy score and canonicalizer in the
    benchmark.  Batching therefore groups conformers of equal ``n_atoms``
    (see :func:`uniform_batches`).

    ``energy_target``:
      * ``"formation"`` -- ``formation_energy`` (default). Comparable across
        different molecules, unlike total energy which is dominated by an
        enormous composition-dependent offset.
      * ``"total"`` -- raw ``dft_total_energy``.

    ``center`` additionally subtracts each molecule's mean target energy, so the
    model must predict *conformational* energy differences.  Forces are the
    gradient of the energy and are unaffected by any per-molecule constant, so
    this changes the energy task only -- and it is the right task, because a
    model that only learned per-molecule offsets would have zero force skill
    while showing a small energy MAE.
    """
    import h5py
    path = path or SPICE_FILE
    key_set = list(keys)
    out = []
    rng = np.random.default_rng(seed)
    with h5py.File(path, "r") as h:
        for k in key_set:
            if k not in h:
                continue
            g = h[k]
            c_total = g["conformations"].shape[0]
            sel = np.arange(c_total)
            if max_conformers_per_molecule and c_total > max_conformers_per_molecule:
                sel = np.sort(rng.choice(c_total, max_conformers_per_molecule,
                                         replace=False))
            R = np.asarray(g["conformations"][:])[sel] * BOHR_TO_ANG
            if energy_target == "formation" and "formation_energy" in g:
                E = np.asarray(g["formation_energy"][:])[sel] * HARTREE_TO_KCAL
            else:
                E = np.asarray(g["dft_total_energy"][:])[sel] * HARTREE_TO_KCAL
            F = -np.asarray(g["dft_total_gradient"][:])[sel] * GRAD_TO_FORCE
            e_ref = float(E.mean()) if center else 0.0
            out.append({
                "key": k,
                "subset": _decode(g["subset"][:]) if "subset" in g else "unknown",
                "smiles": _decode(g["smiles"][:]) if "smiles" in g else "",
                "Z": torch.tensor(np.asarray(g["atomic_numbers"][:]), dtype=torch.long),
                "R": torch.tensor(R, dtype=torch.float32),
                "E": torch.tensor(E - e_ref, dtype=torch.float32),
                "E_ref": e_ref,
                "F": torch.tensor(F, dtype=torch.float32),
                "conf_index": torch.tensor(sel, dtype=torch.long),
            })
    return out


def uniform_batches(records, batch_size: int = 32, shuffle=False, seed: int = 0):
    """Yield batches of conformers that all share one atom count.

    Every batch is ``(R (b,n,3), E (b,), F (b,n,3), Z (n,), meta)`` with a single
    ``n``, so the existing ``(B, N, D)`` metric and canonicalization code applies
    unchanged and no masking is needed.  ``meta`` carries the molecule key and
    conformer index of each row, which are the ``example_id`` / grouping fields
    the plan's per-example schema requires (and the cluster-bootstrap unit).
    """
    by_n = {}
    for rec in records:
        by_n.setdefault(int(rec["R"].shape[1]), []).append(rec)
    rng = np.random.default_rng(seed)
    n_keys = sorted(by_n)
    if shuffle:
        rng.shuffle(n_keys)
    for n in n_keys:
        rows = []          # (key, subset, conf_i, R, E, F, Z)
        for rec in by_n[n]:
            for i in range(rec["R"].shape[0]):
                rows.append((rec, i))
        if shuffle:
            order = rng.permutation(len(rows))
            rows = [rows[i] for i in order]
        for s in range(0, len(rows), batch_size):
            chunk = rows[s:s + batch_size]
            R = torch.stack([r["R"][i] for r, i in chunk])
            E = torch.stack([r["E"][i] for r, i in chunk])
            F = torch.stack([r["F"][i] for r, i in chunk])
            meta = {
                "molecule_key": [r["key"] for r, _ in chunk],
                "subset": [r["subset"] for r, _ in chunk],
                "conf_index": [int(r["conf_index"][i]) for r, i in chunk],
                "example_id": [f"{r['key']}#{int(r['conf_index'][i])}" for r, i in chunk],
                "n_atoms": n,
            }
            yield R, E, F, chunk[0][0]["Z"], meta


# --- atomic masses (for the mass-weighted / inertia-tensor variant, §12) ----
# Standard atomic weights, indexed by atomic number (0 = placeholder).
_MASSES = [0.0,
           1.008, 4.0026, 6.94, 9.0122, 10.81, 12.011, 14.007, 15.999, 18.998,
           20.180, 22.990, 24.305, 26.982, 28.085, 30.974, 32.06, 35.45, 39.948,
           39.098, 40.078, 44.956, 47.867, 50.942, 51.996, 54.938, 55.845,
           58.933, 58.693, 63.546, 65.38, 69.723, 72.630, 74.922, 78.971,
           79.904, 83.798, 85.468, 87.62, 88.906, 91.224, 92.906, 95.95, 97.0,
           101.07, 102.91, 106.42, 107.87, 112.41, 114.82, 118.71, 121.76,
           127.60, 126.90, 131.29]


def atomic_masses(Z: torch.Tensor) -> torch.Tensor:
    """Atomic masses for atomic numbers ``Z``, for the mass-weighted covariance.

    The plan (§12) asks for both uniform weights and "a chemically meaningful
    deterministic weighting"; mass weighting turns the covariance into the
    inertia tensor, whose principal axes are the physically standard molecular
    frame.
    """
    table = torch.tensor(_MASSES, dtype=torch.float32, device=Z.device)
    zc = Z.clamp(0, len(_MASSES) - 1)
    return table[zc]
