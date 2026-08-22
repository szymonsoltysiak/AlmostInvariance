# ICLR large-scale real-data experiment plan (Stage 1 audit)

Status: **Stage 1 complete.** Written after a full read of `stabench/` (6,966 LoC,
83/83 tests green at commit `efbc35a`) and a live probe of every dataset host.

This document is the contract for Stages 2-7. It records what already exists and
is reused, what must be built, the frozen-config candidates, expected compute,
and the data-availability situation.

---

## 1. Existing components that are reused as-is

The new experiments enter as additional `stabench` phases/datasets/methods. No
parallel benchmark is created, and no unrelated code is refactored.

| Need | Existing component | Reuse verdict |
|---|---|---|
| Method interface | `methods/base.CanonMethod` + `output.CanonOutput` | **As-is.** `CanonOutput` already separates canonical object / pose / frame / finite frame / probability frame / prediction, and carries `raw` + `diagnostics` dicts. Every new method fills the same schema. |
| Object-space bridge | `methods/base.canonical_cloud`, `as_canonical_fn`, `as_prob_fn`, `samples_weights` | **As-is.** This is what lets a pose selector, a collapsed frame and a Boltzmann mixture be scored by one metric suite. Central to §2's "same evaluation interface" quality gate. |
| Group interface | `groups/base.Group` (+ `SO2`, `SO3`, `Cyclic`, `Permutation`, `build_group`) | **As-is** for SO(3)/S_n. SO(2) yaw needs no new group. |
| Rotation utilities | `groups/rotations`: `rot2d`, `ortho6d_to_matrix`, `project_to_so3`, `geodesic_angle`, `axis_angle_to_matrix`, `wrap_angle`, `is_rotation` | **As-is.** `geodesic_angle` is exactly §7's `d_G(a(X_t), a(X_{t+1}))`; `project_to_so3` is the polar-decomposition probe that exposes a relaxed frame's hidden pose jump. |
| Invariance / orbit / identity | `metrics/defects.py` | **As-is.** Already labels estimates as sampled vs enumerated (never "certified sup"), satisfying §3.1. |
| Unified sensitivity | `metrics/sensitivity.robust_object_sensitivity` | **As-is.** This *is* the §3.3 fixed-radius estimator: Dirac-embedding, gradient-free, works for differentiable and grid methods alike, multi-restart. `eval.py` already reports median/p95/p99/max. |
| Gradient sensitivity | `jacobian_sensitivity` (power iteration on `J^T J`), `adversarial_sensitivity` (multi-restart PGD) | **As-is.** `jacobian_sensitivity` covers §16's `||DC(X)||` local spectral-norm estimate. |
| Probability-frame metrics | `metrics/probframe.py`: entropy, normalized entropy, effective support/modes, valid coverage, symmetry mass, mode recall/precision, exact-EMD Wasserstein sensitivity, `expected_sample_orbit_defect` | **As-is.** Already enforces §3.2's separation of `E[d(Y,Gx)]` from `d(E[Y],Gx)`. |
| Frame rigidity | `metrics/rigidity.frame_rigidity` | **As-is.** Emits `orthogonality_defect`, `det`, `sigma_min`, `sigma_max`, `condition_number` — §22's "always report rigidity with sensitivity". |
| Jump vs steep-continuous | `metrics/jumps.refinement_jump_test` | **As-is** for the §22 refinement test; needs a temporal `path_fn` adapter (see §2 below). |
| Degeneracy scores | `metrics/degeneracy.py` raw + normalized (`so3_eig_gap_normalized`, `so2_moment_score_normalized`, `sorting_gap_normalized`) | **Extended,** not replaced. New: yaw eigengap `s_yaw`, molecular `s_12`/`s_23`/`s_PCA`. Same normalized-and-dimensionless convention. |
| Metric battery driver | `eval.evaluate_method` | **As-is.** Already runs invariance, orbit, identity, 3 sensitivity levels, degeneracy, rigidity, pose uncertainty, distributional orbit, Wasserstein sensitivity, downstream utility, cost (`cost_sec_per_batch`, `peak_mem_mb`, `n_output_poses`, `nan_in_output`). This single function satisfies most of §27's Metrics gate. |
| Serialization | `eval.strip_tensors`, `eval.per_example_table` | **As-is** for per-example retention. |
| Reproducibility | `reproducibility.RunManifest` | **As-is.** Already records config, seed, git commit + dirty flag, env, argv, timestamped run dir. Covers most of §1. |
| Statistics | `stats.py`: `bootstrap_ci`, `tail_stats`, `cohens_d`, `failure_count`, `seed_summary` | **Extended.** Needs paired + grouped (cluster) bootstrap and Spearman-with-CI (see §2). |
| Power-law fits | `experiments/scaling_laws._loglog_fit` (slope + bootstrap CI + n) | **Promoted** to a shared module; already does §20's log-log fit with CI. |
| Figures / tables | `report.py`: `plot_pareto`, `plot_conditioned` (quantile bins, mean + p95), `plot_sequence`, `markdown_table`, `write_markdown` | **Extended.** `plot_conditioned` is close to Figure 2; needs log-x, p99, and per-bin counts. |
| Perturbations | `perturbations.py`: gaussian, dropout, outliers, `occlusion` (half-space crop) | **Extended.** §9 wants *sensor-realistic* occlusion, not IID dropout — a ray-based occluder is added. |
| Existing phase templates | `phase3_pointclouds` (real data + stratification + correlation), `phase5_molecular` (force diagnostic), `phase6_temporal` (frame velocity, polar probe, static-vs-moving control), `downstream` (probe + class-balanced near/far Σ + bootstrap CI) | **Templates.** The new phases follow these patterns closely; `phase5`'s MD17 null result is the explicit baseline that §17 asks SPICE to explain. |
| CLI + Makefile | `run.py` subcommands, `Makefile` phase targets | **Extended** with new subcommands and `iclr-*` targets. |

**Net assessment:** roughly 70% of the required machinery already exists and is
directly reusable. The genuinely new work is data engineering (two large real
datasets), domain-specific degeneracy scores, differentiable-through-canonicalizer
energy/force models, a retrieval task, and the paper-artifact layer.

---

## 2. Components that must be built

### 2.1 Data layer
- `datasets/waymo.py` — Waymo Open Dataset **v2.0.1** (modular parquet) reader.
  Chosen over v1.4 tfrecord deliberately: v2 is Parquet, so it needs only
  `pyarrow` (installed, 25.0.1) and **avoids the `waymo-open-dataset-tf`
  TensorFlow version pin entirely**. Components used:
  `lidar`, `lidar_box`, `lidar_pose`, `vehicle_pose`, `lidar_calibration`,
  `stats`. Provides per-object crops, `laser_object_id` (track id),
  `num_lidar_points_in_box` (visibility), `timestamp_micros`, box pose/dims.
- `datasets/lidar_objects.py` — dataset-agnostic `SequentialLidarObjects`
  interface (object crop, track id, time index, range, visibility, box dims)
  so the flagship analysis code never touches a vendor-specific schema.
- **Object-crop cache** (`data/cache/waymo-objects/*.npz` + a parquet index) so
  A1-A5 never re-decode. Cache key = (dataset version, split, log id, filters).
- `datasets/spice.py` — SPICE 2.0.1 HDF5 reader with **molecule-level** splits
  (group key + SMILES), unit conversion (bohr→Å, hartree→kcal/mol,
  forces = −`dft_total_gradient`), and `subset` labels retained for §17.

### 2.2 Degeneracy scores (into `metrics/degeneracy.py`)
- `yaw_eigengap_normalized(X) = (λ₁−λ₂)/(λ₁+λ₂+ε)` on the **horizontal**
  covariance — the primary `s_yaw` of §4.2.
- `yaw_sign_moment(X)` — the degeneracy statistic of the 180° sign rule itself
  (§4.3 explicitly requires the sign rule to carry its own statistic).
- `pca3_gaps(X) → (s₁₂, s₂₃, s_PCA=min(s₁₂,s₂₃))` with optional mass weighting
  (§12 wants both uniform and a chemically meaningful weighting).

### 2.3 Methods
- SO(2)/yaw hard canonicalizer: principal horizontal axis + documented
  deterministic 180° rule (records the **raw pre-modulo angle**, per §4.3 —
  this is what makes tears visible).
- Yaw relaxed / finite / Boltzmann variants: mostly parameterisations of the
  existing `SO2SoftCollapse`, `FiniteFrame`, `BoltzmannFrame` on the existing
  `SO2`/`Cyclic` groups.
- Group averaging (§2G): new `GroupAveraging` method with exact (finite) and
  grid/MC (continuous) modes, reporting `n_group_evals` so it never gets
  "free" compute.
- Native equivariant baselines (§2H): a small vector-neuron/VN-style invariant
  point encoder for LiDAR, and an E(3)-equivariant energy model for SPICE.
  Deliberately *not* over-tuned, per §2H.
- Differentiable canonicalization layer for SPICE so `F = −∇_X E_θ(X)`
  propagates **through** the canonicalizer (§13). `PCAFrameSO3` is already
  autograd-friendly (its NaN-at-degeneracy behaviour is itself a finding).

### 2.4 Statistics (into `stats.py`)
- `paired_bootstrap_ci` — paired CIs on the same test examples (§20).
- `grouped_bootstrap_ci` — **cluster bootstrap over track ids / molecule ids**.
  Required: Waymo frames within a track and SPICE conformers within a molecule
  are strongly correlated, and treating them as independent would inflate every
  headline CI.
- `spearman_ci` — Spearman ρ with bootstrap CI and n (§20 prefers Spearman).
- `partial_analysis` — stratified/partial correlation for the §21 confounder
  controls (point count, range, size, track length, n_atoms, molecule identity,
  coordinate scale).
- Promote `_loglog_fit` to `stats.loglog_fit` with an explicit fitted range.

### 2.5 Reporting
- `report.plot_degeneracy_conditioned` — log and quantile bins, p50/p95/p99
  bands, **per-bin sample counts printed on the figure** (§20, §27).
- `report.plot_cdf` — Figure 1's `P(s<t)` with stratification.
- `report.plot_track_panel` — Figure 3's shared-time-axis multi-panel.
- `report.plot_failure_modes` — Figure 4's four-mechanism comparison.
- `report.latex_table` — §7's LaTeX output alongside Markdown/CSV/JSON.
- `experiments/paper_artifacts.py` — regenerates **every** figure and table from
  stored per-example results with no model re-runs (`make iclr-figures`,
  `make iclr-tables`).

### 2.6 Per-example record schema
A single flat, columnar per-example record (parquet) carrying every field §1
lists, written by all new phases. `RunManifest` already covers the run-level
fields (git commit, seed, config, env); the per-example table adds
`example_id`, `track_id`, `time_index`, `dataset_version`, `split`,
degeneracy scores, raw canonical angle, invariance/orbit/sensitivity estimates,
identity preservation, downstream loss, runtime, peak memory,
`n_group_evals`, `n_output_poses`, eigenvalues/gaps, `det`/`sigma_min`/
`orthogonality_defect`, pose-distribution weights, entropy, valid-mode mass.

### 2.7 Numerical-check harness
- Group-grid refinement sweep (§22) as a reusable helper.
- Adversarial-restart convergence check (does p99 keep rising with restarts?).
- Temporal-jump refinement: adapt `refinement_jump_test` to real tracks by
  interpolating **between consecutive real sweeps** and re-measuring the maximum
  increment. Note honestly that real 10Hz LiDAR has a floor on temporal
  refinement — genuine sub-frame refinement requires interpolated geometry, and
  the verdict will be reported with that caveat rather than overstated.

---

## 3. Data availability

Probed live on 2026-08-22.

| Dataset | Status | Detail |
|---|---|---|
| **Waymo Open Dataset** | **Credential-blocked → user is providing access** | Anonymous GCS returns HTTP 401 on `storage.objects.list` for both `waymo_open_dataset_v_1_4_3` and `waymo_open_dataset_v_2_0_1`; plain bucket GET returns 403. Requires accepting the license at waymo.com/open with a Google account, then authenticating. `gcloud` was **not** installed; I installed Google Cloud SDK 581.0.0 to `/home/szymon/google-cloud-sdk` (no sudo). **Action needed from the user** — see §6. |
| **SPICE 2.0.1** | **Available, downloading** | Official HDF5 `SPICE-2.0.1.hdf5`, 37.5 GB, Zenodo record **10975225** (the DOI the `openmm/spice-dataset` README points to). Schema verified on the 26 MB "SPICE Test Set 1" (Zenodo 19633352, kept as the Stage-2 integration fixture): per-molecule groups with `atomic_numbers`, `conformations` (bohr), `dft_total_energy` (hartree), `dft_total_gradient` (hartree/bohr), `formation_energy`, `smiles`, **`subset`**. `subset` gives the naturally occurring subpopulations §17 asks for, and the per-molecule grouping gives leakage-free molecule-level splits for free. |
| MD17 aspirin | Already wired | `datasets/real.prepare_md17`. Needed as the §17 comparison baseline against the existing null result. |
| ModelNet40 | Already wired | Not needed for A/B. |
| PatchCamelyon (opt. C) | Deferred | Priority 9. |
| JetClass (opt. D) | Deferred | Priority 10. |

### Waymo scale estimate (once authorized)
v2.0.1 perception: 798 training / 202 validation segments, ~20 s each at 10 Hz
(~200 frames/segment). Vehicle cuboids run ~30-60 per frame. Even the
**validation split alone** yields on the order of 10⁶ vehicle observations
across ~10⁴ tracks — far more than the §25 Stage-5 requirement. I will pull
`lidar`/`lidar_box`/`lidar_pose`/`vehicle_pose`/`stats` components only (not
camera imagery), which is the dominant size saving.

### Local resources
- Disk: 754 GB free on `/` (SPICE 37.5 GB + Waymo subset well within budget).
- GPU: RTX 6000 Ada, 48 GB total but **44.2 GB held by another user's 2-day job**
  (`sonor`, PID 2985223), leaving ~4.9 GB. Per decision, all models are designed
  to fit **≤4.5 GB** with config-driven sizes; the ceiling is recorded in every
  manifest and stated in the report. This is adequate because every claim here is
  about *relative* failure modes across symmetry methods, not absolute SOTA.
- CPU: 48 cores, 125 GB RAM — ample for parallel parquet decode and caching.

---

## 4. Proposed frozen configuration (candidate; frozen at Stage 4, not now)

Deliberately **not** frozen yet: §25 requires the medium pilot to set sensitivity
radii and bin edges, and §25 forbids tuning on the final test set.

| Knob | Candidate | Set by |
|---|---|---|
| Sensitivity radii ε (Waymo) | {0.02, 0.05, 0.10} m, absolute metric units | Stage-3 pilot: pick radii where the estimator is neither saturated nor in the noise floor |
| Sensitivity radii ε (SPICE) | {0.005, 0.01, 0.02} Å, physically small | Stage-3 pilot |
| Adversarial restarts | 16 (headline), 64 (convergence check) | Stage-6 restart refinement |
| SO(2) eval grid | 720 (0.5°), refined ×2/×4 | Stage-6 grid refinement |
| SO(3) eval grid | 4608 + 64 MC restarts, refined | Stage-6 |
| Near-Σ thresholds | report the whole `t` sweep {0.005,0.01,0.02,0.05,0.1,0.2}; no single canonical threshold | §20 threshold sensitivity |
| Degeneracy bins | 10 quantile bins **and** decade log bins, both shown with counts | §3.4 |
| Seeds | 1 for pilot; 3 for headline training | §20 |
| Bootstrap | 2,000 resamples; **cluster** on track id (Waymo) / molecule id (SPICE) | §20 |
| Jump thresholds θ | 30°, 60°, 90°, 150° | §7 |
| Track length filter | ≥ 20 observations for temporal analysis | Stage-3 |
| Min points/object | ≥ 20 interior LiDAR points (with a sweep, since this filter interacts with `s_yaw`) | Stage-3 |
| Boltzmann temperatures | geometric sweep over ~5 values | Stage-3 |
| Finite-frame K | {1, 2, 4, 8} | §2E |

**Known confound to handle explicitly, not paper over:** the minimum-points
filter and `s_yaw` are correlated (sparse objects are more isotropic). §21's
control for point count is therefore not optional decoration — it is the
primary threat to the A2/A3 claims, and the near-Σ effect must be shown to
survive stratification by point count, range, and box size, or reported as not
surviving.

---

## 5. Expected compute

| Stage | Work | Estimate |
|---|---|---|
| 2 | Integration: 100 Waymo objects, 1,000 SPICE conformers | minutes; CPU-dominated |
| 3 | Pilot: 5-20k observations, 10-50k conformers, 1 seed | ~2-4 h incl. caching |
| 5 | Waymo A1-A3 (no training) | ~2-5 h; adversarial sensitivity × methods × ε is the cost driver |
| 5 | Waymo A4 retrieval, 3 seeds × ~8 methods | ~10-20 h at ≤4.5 GB GPU |
| 5 | Waymo A5 intervention paths | ~1-2 h |
| 5 | SPICE B1/B2 energy+force training, 3 seeds × ~7 methods | ~20-40 h (forces need a double backward through the canonicalizer) |
| 5 | SPICE B3/B4 diagnostics | ~2-4 h |
| 6 | Robustness sweeps | ~5-10 h |
| 7 | Artifacts (no model runs) | minutes |

Wall-clock is dominated by SPICE force training under the 4.5 GB ceiling. The
Waymo download and cache build run concurrently on CPU.

---

## 6. Action required from the user (Waymo)

1. Accept the Waymo Open Dataset license at <https://waymo.com/open/licensing/>
   with a Google account (one-time; the terms permit non-commercial research use).
2. Authenticate in this session:
   ```
   ! /home/szymon/google-cloud-sdk/bin/gcloud auth application-default login
   ```
   (or `gcloud auth login`; alternatively drop a service-account JSON key and
   tell me the path, or point me at pre-downloaded segments on local disk).
3. Tell me when it is done and I will verify with a listing of
   `gs://waymo_open_dataset_v_2_0_1/validation/` and begin the cache build.

**Nothing else waits on this.** Experiment B (SPICE, priorities 5-7) is fully
unblocked and proceeds immediately, as does every shared component in §2.2-2.7.

---

## 6b. Status and findings that changed the design

Updated as Stages 2-5 proceed.  Recorded here because several of these are
*findings*, not just progress: they changed what the experiments condition on.

### Done
- **Statistics layer** (§2.4): paired bootstrap, vectorised **cluster** bootstrap
  (0.29 s / 200 resamples on 3x10^5 observations, verified identical to a
  reference loop implementation and ~10x wider than the naive interval under
  realistic within-cluster correlation), Spearman with clustered CI, stratified
  and rank-space partial correlation, log-log fit with CI + R^2 + recorded range,
  quantile/log conditioning with per-bin counts, threshold sweeps.
- **Degeneracy scores** (§2.2): `s_yaw`, the sign-rule statistic, `s_joint`,
  and the molecular `s_12`/`s_23`/`s_pca`/`s_joint`.  All verified invariant to
  the group they measure degeneracy for, and to scale and translation.
- **Waymo v2.0.1 reader**: parquet, no TensorFlow.  Range-image unprojection
  verified against Waymo's own `num_top_lidar_points_in_box`
  (**median count ratio 0.97-0.99 across 60 segments**), and against an analytic
  ground truth to 1e-7 on synthetic range images.  Cache built:
  **347,775 vehicle observations, 60 validation segments, 2.1 GB.**
- **SPICE 2.0.1**: downloaded (37.48 GB, matching Zenodo's stated size) and
  indexed: **113,985 molecules / 2,008,126 conformers** across 26 natural
  subsets, 1 malformed group skipped and counted.  Units verified against
  textbook bond lengths (C-H 1.09 A, aromatic C-C 1.40 A).
- **Yaw group and methods**: `Yaw` = SO(2) about the vertical axis acting on 3D
  clouds (axioms tested); hard PCA selector, relaxed frame with selectable
  channel, coordinate group averaging, and `GroupAveragedModel` feature
  averaging.
- **Experiments A1, A2, A3, B4 implemented** with CLI subcommands, plus 79 new
  tests (`tests/test_iclr_*.py`).

### Findings that changed the design

1. **The accessible singular stratum is the *secondary* channel, in both
   datasets.**  For Waymo vehicles the eigengap is almost never small (median
   `s_yaw` = 0.75) but the **sign-rule** statistic frequently is
   (`P(sign < 0.02)` = 2.9%), and the sign channel is the nearer failure for
   **80%** of observations -- a car silhouette is close to front-back symmetric
   while its footprint is strongly elongated.  In SPICE the vanishing channel is
   `s_23`, essentially never `s_12`.  Conditioning only on the textbook
   `lambda_1 = lambda_2` degeneracy would have examined the wrong stratum in both
   cases and produced a spurious null.  **All experiments now condition on every
   channel separately.**

2. **A relaxed frame only helps on the channel it is built for.**  An
   eigengap-cutoff relaxation never activates on real vehicles (`chi` = 1.0
   throughout), so it provides no protection against the failure that actually
   occurs.  `YawRelaxedFrame` therefore takes a `channel` argument
   (`eigengap` / `sign` / `joint`) and the rosters compare them.

3. **Coordinate group averaging is degenerate, not merely blurry.**  Averaging
   each point over the full yaw circle sends it to the axis, so horizontal
   variance collapses to ~0, not to a "blurred car".  It is kept as the extreme
   Pareto corner (perfect invariance and stability, zero identity), and
   `GroupAveragedModel` (averaging the *model*) is the form used for the
   downstream comparisons, with a measured invariance-vs-compute curve.

4. **Sampling weights matter for the SPICE headline.**  Capping molecules per
   subset makes the sample subset-balanced, not proportional to SPICE (DES370K
   is 17% of the dataset but 7% of a capped sample, and is among the most
   near-degenerate subsets).  The headline `P(s<t)` is now an
   inverse-probability (Horvitz-Thompson) estimate with a reported effective
   sample size; the unweighted number is retained for subset-to-subset
   comparison.  The correction moved the tail estimate by ~2.5x.

5. **Collinear molecules must be counted separately.**  A linear molecule has
   `lambda_2 = lambda_3 = 0`, so `s_23 = 0` *exactly*: it has an exact `O(2)`
   stabiliser rather than being near-degenerate.  Reporting these together with
   polyatomic molecules overstated the near-singular mass, so the strata are
   reported separately and the polyatomic stratum is the headline.

6. **A2 and A3 probe different regimes, and this must be stated.**  A fixed
   small-radius perturbation does *not* flip the sign rule for a finite sample
   from a symmetric distribution, because the third moment there is a small
   random number of order `sqrt(N) sigma`, not zero.  The real-data tearing in A3
   is driven by the substantial change in the *visible point set* between
   consecutive frames under occlusion.  Both are legitimate and they measure
   different things; the report says so rather than treating them as one
   quantity.

7. **A bug the tests caught, worth recording.**  The box-containment prefilter
   originally bounded the horizontal offset by `max(half_extent)`; because the
   heading rotation preserves the xy radius the correct bound is the xy diagonal
   `sqrt(half_x^2 + half_y^2)`.  The too-tight bound silently clipped the
   extremal points along each box's long axis -- exactly the points that dominate
   `lambda_1` -- biasing `s_yaw` downward.  Found by a brute-force equivalence
   test before any data was cached, fixed, and now guarded.

8. **The molecular energy/force experiment needed two design corrections, both
   found by a guard rather than by inspection.**

   *First*, the coordinate backbone was a sum of independent per-atom terms,
   `E = sum_i phi(z_i, x_i)`.  The force on an atom is then `-d/dx_i phi(z_i,
   x_i)`, which depends only on that atom's own position: the architecture
   **cannot represent an interatomic force at all**.  Trained on SPICE it sat
   exactly at the "predict zero forces" baseline (force MAE 12.2795 against a
   baseline of 12.2760), so every near/far-Sigma ratio it produced was noise.
   Replaced by `CoordinateInteractionModel`, which sums over pairs on the raw
   coordinate *difference* `x_i - x_j`.  Using the difference vector rather than
   its norm is the point: interactions become representable while the model stays
   orientation-sensitive, so the canonicalizer is still what must supply
   invariance.  It is now the exact counterpart of the invariant baseline -- the
   only difference between them is vector versus norm -- which makes
   "canonicalize then learn" versus "build the invariance in" a controlled
   comparison.

   *Second*, SPICE has a **median of 2 conformers per molecule**, so sampling
   molecules at random gives a chemically diverse but conformationally sparse
   training set from which no force field can be fit.  Two scopes are now
   available: `transfer` (molecule-level split across many molecules, which the
   4.5 GB compute ceiling cannot make work and which is retained as a documented
   null), and `pes` (a within-molecule potential-energy-surface diagnostic over a
   few conformer-dense molecules, with a conformer-level split declared as such).
   The `pes` molecules were chosen by two measurable criteria read off the index
   -- many conformers and real probability mass below `s_PCA = 0.05` -- not by
   trying candidates and keeping whichever gave the nicest result.

   Every trained number is now reported beside the predict-zero baseline, with an
   explicit `learned?` column, so an undertrained model can never be presented as
   a finding.

9. **The optional experiments (§18, §19) turned on two measurements about the
   group actions themselves.**

   *Images.* Rotating an image by a generic angle is **not** an exact group
   action on a pixel grid: a rotate-then-unrotate round trip loses 17-34% of the
   image standard deviation to interpolation and corner cropping, while at
   multiples of 90 degrees it loses exactly 0.  A continuous-SO(2) study would
   therefore have measured resampling error rather than canonicalization
   behaviour.  **C4 is used as the primary group**, where the action is an exact
   pixel permutation, the invariance of an invariant method really is zero, and
   the discrete choice among four orientations is a genuine hard
   canonicalization with a genuine tear.  The continuous methods are retained as
   a secondary comparison, always reported against the measured floor.

   *Sets.* Permuting a set **is** exact, so the permutation experiment carries
   no analogous floor -- a cleaner setting than the image one, and worth stating
   as the reason the two experiments are not directly comparable on invariance
   numbers.

10. **Population geometry differs sharply between domains, in the same theory.**
    Waymo vehicles almost never approach their eigengap stratum
    (`P(s_yaw<0.02)` = 0.019%) but frequently approach the sign stratum (2.7%).
    Real jets sit essentially *always* near their permutation tie set:
    `P(normalised gap < 1e-3)` = 0.83, median 1.4e-4, because adjacent low-`pt`
    particles in a 32-particle jet have nearly identical `pt`.  The topology is
    the same; what differs is how much probability mass the data puts near the
    singular set, which is precisely the distinction the manuscript draws.

11. **The "already invariant backbone" failure mode recurred twice more and is
    now the first thing to check for any new domain.** After the molecular
    per-atom backbone, the image CNN ended in global average pooling -- which is
    invariant to any permutation of spatial positions, rotations included -- so
    it was already almost rotation invariant (logit change 4e-4 under a quarter
    turn) and canonicalization had nothing to fix.  The set experiment needed the
    same care, which is why `SetOrderSensitiveMLP` flattens rather than pools.
    In every case the fix is the same: the downstream backbone must be
    *sensitive* to the nuisance group, or the experiment measures nothing.

### In progress / remaining
**Done:** A1, A2, A3, A4, A5, B4, B1-B3 (both scopes), C (PCam), D (JetClass),
plus the artifact and final-report regeneration paths.  213 tests.

**Remaining:**
- Stage 4 protocol freeze and Stage 6 robustness sweeps are partly done -- the
  restart-convergence check, the power-law range sweep and the threshold sweeps
  are in place; group-grid refinement for the image and set groups is not.
- Multi-seed runs.  Everything reported so far is a single seed; §20 asks for
  three on the headline results, which is a rerun rather than new code
  (`--seed`).
- Pedestrians: A1 shows vehicles rarely approach the *eigengap* stratum because
  they are elongated.  Pedestrians are approximately vertical cylinders and so
  should be horizontally near-isotropic, making them the natural class for that
  channel.  Worth caching (§4.1 explicitly allows it) to test whether the effect
  is class-dependent rather than absent -- this is the single most informative
  remaining addition, since it would test the population claim on a class the
  theory predicts should behave oppositely.
- The A5 intervention needs a different knob to probe the eigengap channel: its
  two validity checks came back negative because occluding a vehicle leaves it
  elongated.  A within-track sweep that genuinely reduces horizontal anisotropy
  (for example progressive truncation along the long axis) would be the fix.

---

## 7. Deviation log

Deviations from the brief, with reasons. Kept current through Stage 7.

| # | Brief | Deviation | Reason |
|---|---|---|---|
| 1 | §4.1 "largest practical official Waymo perception dataset" | Using **v2.0.1 modular parquet** rather than v1.4 tfrecord | Same data; avoids the `waymo-open-dataset-tf` TensorFlow pin, which is a real install-failure risk. Reader needs only `pyarrow`. |
| 2 | §11 "Prefer SPICE if practical" | Using SPICE **2.0.1** (37.5 GB, Zenodo 10975225) | It is the current official release and the one the upstream README points to; strictly larger and more diverse than 1.1.4. |
| 3 | §20 "at least 3 training seeds" | 1 seed at Stage 3, 3 seeds at Stage 5 | Exactly as §20 instructs for expensive experiments. |
| 4 | §2H equivariant baseline | Small, deliberately un-tuned | §2H explicitly says not to over-optimize it. Stated as a limitation rather than presented as a fair SOTA comparison. |
| 5 | GPU | All models ≤4.5 GB | 44.2/48 GB held by another user's job. Sizes are config-driven so headline numbers can be regenerated at larger scale. |

## 8. How final runs are executed

A run marked `--final` refuses to start from a dirty working tree, so its
numbers trace to a named commit. That guard interacts badly with a long queue:
editing anything tracked while the queue drains makes every later run fail. It
did, and five runs were lost that way.

Final runs are therefore executed from a git worktree detached at the commit
being frozen, which is immune to edits in the main checkout:

```sh
git worktree add --detach "$WT" "$(git rev-parse HEAD)"
ln -s "$REPO/data"  "$WT/data"      # 61 GB, gitignored, shared not copied
ln -s "$REPO/.venv" "$WT/.venv"
printf '/data\n/.venv\n' >> "$REPO/.git/info/exclude"   # symlinks are not
                          # matched by the "data/" and ".venv/" gitignore
                          # entries, and a linked worktree consults the
                          # COMMON git dir's exclude file, not its own
cd "$WT" && "$REPO/.venv/bin/python" -m stabench.run <experiment> \
    --final --seed 0 --out-root "$REPO/runs"
```

Results land in the main `runs/` tree where every generator looks. Verified
mid-run: main checkout dirty, worktree clean, guard passes.

Two further traps, both hit in practice:

* **Do not gate a queued run on `pgrep -f "stabench.run ..."`.** The shell that
  writes the driver script has the pattern in its own command line, as heredoc
  text, so `pgrep` matches the launcher and the driver waits on its own parent
  forever. Run the queue sequentially instead; then no waiting is needed.
* **`end_time` in a manifest is the time of the last manifest write**, not the
  run's end. Manifests are written early on purpose, so a killed run keeps a
  stamp that looks like a two-second success. Presence of the results file is
  what distinguishes them, and `validate-results` lists the directories that
  have a manifest and no results.

`python -m stabench.run validate-results --stopping-conditions` renders §28 as
a checklist, each item resolved by querying the stored runs.
