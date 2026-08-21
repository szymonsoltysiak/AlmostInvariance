# Coverage of EXPERIMENTS_PLAN.md

How each requirement of the brief maps onto the implementation.

## Shared benchmark architecture ("Create reusable modules for ...")

| Requirement | Where |
|---|---|
| group actions | `groups/` (`Group` ABC + SO2, Cyclic, SO3, Permutation) |
| datasets | `datasets/synthetic.py`, `datasets/loops.py`, `datasets/real.py` |
| canonicalization methods | `methods/` |
| group-aware distances | `distances.py` |
| orbit optimization | `orbit.py` (calibrated per group) |
| perturbations | `perturbations.py` |
| training | `experiments/*` runners + integration test harness |
| evaluation | `eval.py` |
| experiment tracking | `reproducibility.py` (`RunManifest`) |
| statistical aggregation | `stats.py` |
| automated reporting | `report.py` |

Every group supports identity, sampling, composition, inversion, action,
intrinsic distance, dense grids (where applicable), and element validation
(`groups/base.py`; tested in `tests/test_groups.py`).

Every model returns a structured `CanonOutput` distinguishing canonical object,
pose, frame matrix, finite frame set, pose distribution, task prediction and
numerical diagnostics (`output.py`). Normalisation / projection / argmax /
near-zero denominators are recorded in `raw`/`diagnostics`.

## Core metrics

- **Invariance defect** compares outputs across transformed versions
  (`metrics/defects.invariance_defect`).
- **Orbit defect** solves `inf_g d(C(x), g·x)` (`orbit.OrbitSolver`), calibrated
  with known on-/off-orbit pairs (`orbit.calibrate`, `tests/test_orbit.py`).
- **Sensitivity at three levels**: random finite differences, Jacobian spectral
  norm via JVP/VJP power iteration, and multi-restart projected adversarial
  (`metrics/sensitivity.py`). Random FD is explicitly labelled `local`, never a
  global Lipschitz estimate.
- **Matrix frames** record `‖AᵀA−I‖_F, |det A|, σ_min, σ_max, κ`
  (`metrics/rigidity.py`).
- **Probability frames** record entropy, effective mode count, valid-pose
  coverage, symmetry-equivalent mass and Wasserstein sensitivity
  (`metrics/probframe.py`).

## Non-negotiable rules

`eval.evaluate_method` scores **every** method for invariance, orbit, identity,
random/Jacobian/adversarial sensitivity, distance to degeneracy, frame rigidity
**or** pose uncertainty, downstream utility and cost. Per-example arrays are
retained (`per_example/*.json`); NaNs / invalid rotations / failures are counted
(`nan_in_output`, `failures`, `_agg` nan counts), never silently dropped.

## Phase 0 — audit
`experiments/phase0_audit.py`: static audit cards for each legacy experiment
(object type, discontinuity source, on-orbit?, invariance measured?, whether the
theorem hypotheses apply) + corrected measurements on the same toy setups, with
learned-checkpoint wrappers exposing pre/post-projection outputs
(`methods/baselines.LearnedPose6D`, `LearnedRelaxedMatrix`). Notes that per-layer
spectral norm ≠ network Lipschitz bound and that ReLU is continuous.

## Phase 1 — controlled synthetic
`experiments/phase1_synthetic.py`: Cₙ, SO(2), SO(3), Sₙ, degeneracy sweeps with
known singular-set coordinates, full method roster (analytic hard, learned
wrappers, relaxed matrix, cutoff-collapse, finite frames, probability frames,
no-canon). Principal outputs: Pareto frontiers + metrics conditioned on
degeneracy.

## Phase 2 — loops & holonomy
`experiments/phase2_loops.py`: eigenvalue-degeneracy loop (Example 9.18),
rotation loop (Exp 2), prism morph (Exp 3). Two discretisations, both directions,
raw group outputs; angle plots use the **raw** pose (no modulo display).

## Phases 3–6
- Phase 3 (`phase3_pointclouds.py`): ModelNet40 under SO(3) + perturbations,
  category-agnostic canonicalization metrics (auto-download).
- Phase 4 (`phase4_pose.py`): symmetry-aware pose ambiguity on synthetic solids
  with exactly-known stabilizers (tetrahedral, octahedral, discretised
  continuous). Compares single-pose / finite-frame / Boltzmann outputs scored
  **modulo the object stabilizer** (valid-pose coverage, symmetry mass, mode
  recall/precision, entropy, perturbation stability). Uses a permutation-
  invariant Chamfer energy so symmetry-equivalent poses share the minimum.
- Phase 5 (`phase5_molecular.py`): rMD17 loader + canonicalization stability.
- Phase 6 (`phase6_temporal.py`): synthetic smooth/static/occluded sequences,
  physical-motion-vs-jitter separation (runnable now).

## Statistical protocol & reproducibility
`stats.py` (bootstrap CIs, effect sizes, tail quantiles, failure counts,
across-seed summaries). `reproducibility.RunManifest` saves resolved config,
seed, git commit + dirty status, software/hardware env, and the invoking
command. Integration test verifies a checkpoint reproduces its evaluation after
reload (`tests/test_integration.py`).

## Testing
- unit: group ops, rotation conversions, distances, cutoff, frame projections,
  probability normalisation, hand-computable metrics (`test_groups`, `test_metrics`).
- property: group laws, isometry, analytic invariance, orbit-distance invariance,
  on-orbit zero distance (`test_groups`, `test_orbit`, `test_metrics`).
- integration: train→save→reload→evaluate→report (`test_integration`).
- regression: corrected toy-case conclusions (`test_regression`).

## Known limitations
- Phase 0's Rotated-MNIST *image* corrections are documented (audit card) but the
  metric suite is point-cloud/group-element native; image-space orbit search is
  not yet implemented (scaffolded).
- SO(3) grids are quasi-uniform (super-Fibonacci), not exhaustive; the orbit
  solver uses closed-form Kabsch, which is exact, so this only affects Boltzmann/
  finite-frame resolution.
- Phase 4 uses synthetic solids with exact stabilizers rather than an
  image-based benchmark (SYMSOL/T-LESS), because the framework is point-cloud/
  group-native and image pose estimation would need a trained vision model.
- Phase 5 uses MD17 (auto-downloadable) rather than rMD17 (Figshare is commonly
  network-blocked); the loader accepts rMD17 files too if placed in `data/rmd17/`.
