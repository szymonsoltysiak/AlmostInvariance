# stabench — Stable Approximate Canonicalization Benchmark

A reproducible framework that measures how canonicalization methods trade
**invariance, orbit fidelity, stability, frame rigidity, uncertainty, task
performance and compute** — the quantities studied in
`../Almost_invariant_continuous_maps.pdf` and specified in
`../EXPERIMENTS_PLAN.md`.

Everything needed to run the benchmarks is implemented and tested. You only need
to (optionally) download the large real-world datasets for Phases 3–5.

## Setup (once)

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -r ../requirements.txt      # torch/cu124 + scientific stack
python -m pytest                            # 61 tests, ~8 s
```

## Run benchmarks

No downloads needed for Phases 0, 1, 2, 4, 6:

```bash
python -m stabench.run phase0            # audit of the legacy experiments
python -m stabench.run phase1 --group SO2   # or SO3 / C3 / S6
python -m stabench.run phase1-all        # SO2, SO3, C3, S6 in one go
python -m stabench.run phase2            # loop / holonomy suite
python -m stabench.run phase4            # symmetry-aware pose ambiguity (synthetic solids)
python -m stabench.run phase6            # temporal consistency (synthetic)
```

Add `--quick` for a fast smoke run, `--seed N`, `--device cpu|cuda`,
`--out-root DIR`. Every run writes to `runs/<name>-<timestamp>/` containing:
`manifest.json` (config, seed, git commit + dirty flag, env), `aggregate/*.json`,
`per_example/*.json`, `figures/*.png`, and `REPORT.md`.

Orbit-solver calibration (sanity check per group):

```bash
python -m stabench.run calibrate --group SO3
```

## Real datasets (Phases 3–5)

Both auto-download (no manual site/transfer needed):

```bash
python -m stabench.run prepare --dataset modelnet40            # ~435 MB (HF mirror)
python -m stabench.run phase3                                  # ModelNet40 under SO(3)

python -m stabench.run prepare --dataset md17 --molecule aspirin   # MD17 (~190 MB)
python -m stabench.run phase5 --molecule aspirin                   # molecular canon. stability

```

`$STABENCH_DATA` controls the download location (default `data/`). MD17
molecules: aspirin, benzene, ethanol, malonaldehyde, naphthalene, salicylic,
toluene, uracil.

**Phase 4 (pose ambiguity)** needs no download: it uses synthetic solids with
exactly-known rotational stabilizers (tetrahedral T=12, octahedral O=24, and
discretised continuous groups for cylinder/cone) and scores pose *modulo the
stabilizer* — showing a single-pose selector recovers only ~1/|Stab| of the
physically-equivalent poses while finite/probability frames recover the orbit.

## Package layout

| module | contents |
|---|---|
| `groups/` | `Group` interface + `SO2`, `Cyclic(Cn)`, `SO3`, `Permutation(Sn)`; rotation conversions |
| `output.py` | `CanonOutput` schema (object / pose / frame / finite frame / distribution / prediction / diagnostics) |
| `distances.py`, `orbit.py` | object metric + calibrated orbit solver `inf_g d(C(x), g·x)` |
| `metrics/` | invariance & orbit defects, identity preservation, random/Jacobian/adversarial sensitivity, degeneracy scores, frame rigidity, probability-frame uncertainty |
| `methods/` | analytic hard, soft-collapse, relaxed matrix, soft-sort, Boltzmann & finite frames, no-canon, learned-model wrappers |
| `datasets/` | synthetic generators with known degeneracy parameters + loop/morph paths + real loaders |
| `perturbations.py`, `stats.py`, `report.py`, `reproducibility.py` | shared perturbations, bootstrap/effect-size aggregation, figures/tables, run manifests |
| `experiments/` | phase runners 0–6 |
| `run.py` | CLI |

## What the metrics establish

- **H1/H2 (Pareto):** hard analytic methods drive Inv/Orb defects to ~0 but show
  the highest tail (adversarial/Jacobian) sensitivity; see `phase1` Pareto plots.
- **H3 (concentration):** sensitivity rises toward the singular set — the
  `figures/conditioned_*` plots bin each metric by degeneracy score `s(x)`.
- **H4 (relaxation modes):** relaxed frames trade orbit fidelity / rigidity
  (`det→0`, non-orthogonal) for stability; probability frames replace jumps with
  entropy / multimodality.
- **Holonomy (`phase2`):** the oriented eigenvector flips sign after looping the
  repeated-eigenvalue point (endpoint dot ≈ −1) at every discretisation.

See `PLAN_COVERAGE.md` for the point-by-point mapping to `EXPERIMENTS_PLAN.md`.
