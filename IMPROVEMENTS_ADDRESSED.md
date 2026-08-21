# IMPROVEMENTS.md — what was implemented

Maps each experimental improvement (section B) to the change made.  The
"highest-priority paper changes" (A / theory) concern the PDF and are out of
scope for the code.

| # | Improvement | Status | Where |
|---|---|---|---|
| B.1 | Type-correct metrics for probabilistic frames; separate `E[d(y,Gx)]` from `d(E[y],Gx)` | ✅ | `metrics.expected_sample_orbit_defect` → `result["distributional_orbit"]` (`expected_sample_orbit_defect` vs `mean_blur_orbit_defect`) |
| B.2 | Replace `nan` sensitivity for probability frames with adversarial Wasserstein sensitivity | ✅ | `metrics.adversarial_wasserstein_sensitivity`; eval now emits `wasserstein_sensitivity` for Boltzmann/finite frames (Phase 1 "Wass sens" column) |
| B.3 | Reserve sup/inf for certified; label sampled measurements empirical | ✅ | `invariance_defect`/`orbit_defect` carry `estimator` (`exact-enumeration` / `empirical-sampled` / `exact-closed-form`), `n_group_samples`, `is_upper_estimate` |
| B.4 | Degeneracy-conditioned curves as principal result; normalized degeneracy variables | ✅ | `metrics.NORMALIZED_DEGENERACY_SCORES` (`(λ₁−λ₂)/tr`, `‖m‖/Σr³`, `gap/range`); Phase 1 conditioned plots use the normalized score on the x-axis |
| B.5 | Estimate scaling laws (log-log slopes + CIs), not endpoint ratios | ✅ | new `scaling_laws` experiment: PCA vs 1/eigengap, SO2 vs 1/‖m‖, soft-sort vs 1/τ, relaxed σ_min vs eigengap, bootstrap CI |
| B.6 | Test H5 directly with a mixture `P_α` | ✅ | new `h5_mixture` experiment: sweeps α, reports mean/p95/p99 sensitivity + failure rate + mean invariance |
| B.7 | Repeated runs / uncertainty intervals | ✅ | Phase 1 runs multiple seeds (default 3) and reports **mean ± CI95** (bootstrap) per metric |
| B.8 | Improve adversarial protocol spec + restart convergence | ✅ (partial) | sensitivity dicts record `kind`, `radius`, `restarts`; random vs adversarial compared at the same radius; NaN-guarded gradients |
| B.9 | Separate jumps from steep-but-continuous changes via refinement | ✅ | `metrics.jumps.refinement_jump_test`; Phase 2 emits verdicts (`jump` for hard PCA, `steep_continuous` for relaxed) |
| B.10 | Refine stabilizer experiments; don't call the discretized grid a stabilizer order; mode precision; mass-threshold recall | ✅ | Phase 4 reports exact group elements (verified by tests), continuous groups labelled `~reps`, mode precision + recall (mass-threshold significance) |
| B.11 | Normalize entropy / mode counts | ✅ | `metrics.normalized_entropy` (`H/log K`), `effective_support`; used in eval + Phase 4 |
| B.12 | Clarify the temporal experiment (state what changes; report velocities/collapse) | ✅ (partial) | Phase 6 documents the static-sequence noise (σ=0.005 sensor noise) and reports frame velocity/accel + collapse (`min_abs_det`) over time |
| B.13 | Match / report compute budgets | ✅ (partial) | eval records `cost_sec_per_batch`, `peak_mem_mb`, `n_output_poses`; Phase 1 keeps a cost column |
| B.14 | Expand/stratify real-data eval; correlate sensitivity with distance-to-Σ | ✅ | Phase 3 reports #objects/category, eigengap distribution + fraction near Σ, **category-stratified** PCA sensitivity (bootstrap CI), and the **Pearson/Spearman correlation of per-object sensitivity with 1/eigengap** (`stratified.json`) |
| B.15 | Add a downstream consequence | ✅ | new `downstream` experiment: rotation-consistency + accuracy of a nearest-template classifier, conditioned on distance to Σ (relaxed loses accuracy near Σ; no-canon inconsistent) |
| B.16 | Revisit the identity metric | ✅ (doc) | `identity_preservation` docstring gives the exact definition; ratio 1 = preserved, →0 = collapse; scale-invariant (ratio of orbit-distance spreads) |
| B.17 | Report sensitivity jointly with a fidelity constraint | ✅ (partial) | Phase 1 reports sensitivity **alongside** orbit defect, identity and (for frames) σ_min via `frame_rigidity`, so collapsed methods can't look unconditionally best; Pareto figures plot the joint trade-off |

## Also fixed
- **`so3_cloud` degeneracy control**: the old `scales=[1, 0.6+g, 0.6]` made both
  `g=0` and `g=0.4` degenerate, so `eig_gap` was *not monotone* in distance to Σ
  (this made H5 non-monotone).  Now `scales=[1−g, 1, 1+g]` — a single degenerate
  point at `g=0`, monotone thereafter.  This affects Phase 1 (SO3), Phase 3, H5,
  scaling.  Regenerate `RESULTS.md` numbers with `make all-phases`.

## Round 2 — priority fixes from the review of the improved results

| # | Fix | Where |
|---|---|---|
| 1 | Correct the relaxed σ_min scaling sign/label | `scaling_laws`: now fits σ_min vs the **orientation moment** (the parameter the relaxed frame responds to), slope **+1.0** — σ_min shrinks as the odd moment → 0 (genuine collapse) |
| 2 | Replace the bare soft-sort 1/τ claim with a joint (Δ, τ) analysis | `scaling_laws`: 2-D sweep — slope ≈ **0.53 near a tie** (gap 0.02), ≈ **−0.05 away** (gap 0.3); documents the φ(Δ/τ) structure |
| 3 | Per-sample vs mean-blur orbit in separate columns | `eval` emits `distributional_orbit` (both); Phase 1 report prints the split table |
| 4 | Symmetry precision + valid-mode mass alongside recall | Phase 4 table now shows recall, precision, symmetry mass, **mass outside modes**, concentration-vs-uniform |
| 5 | Uniform-distribution baseline for Boltzmann | Phase 4 adds a `uniform` frame: recall ~0.8 but symmetry mass ~0.03 — shows recall alone is not multimodality |
| 6 | Finite-frame recall as a function of K | Phase 4 `finite_frame_recall_vs_K.json`: recall vs K with the `min(1, K/|Stab|)` bound + cost |
| 7 | Plot the empirical H1 lower envelope | new `h1` experiment: F(L)=min(Inv+Orb) s.t. sensitivity≤L, identity≥η; positive floor at moderate L, Inv+Orb<1e-3 only at sensitivity ≈ hard-aligner's |
| 8 | Category-balance + CIs + trained probe in downstream | `downstream`: bootstrap CIs + a trained **linear probe** on each method's own canonical features (recoverable-info test) |
| 9 | Compute-vs-quality curves for grid/finite methods | Phase 4 K-sweep logs `cost_sec` per K; `eval` logs `peak_mem_mb`, `n_output_poses` |
| 10 | Rephrase MD17 + add force experiment | Phase 5 adds a **frame-induced force-sensitivity** diagnostic (‖(R(x+δ)−R(x))·F‖/‖δ‖ vs eigengap) and states it cautiously (flags problematic differentiation, not a physical discontinuity) |
| — | Unified object-space sensitivity (Dirac embedding) | `metrics.robust_object_sensitivity`: gradient-free adversarial on the canonical object, comparable across all method types |
| — | Polar-decomposition probe | Phase 6 projects the collapsed relaxed frame back to SO(3): the hidden pose jump reappears (raw vel ~0.5 → polar vel ~180°); also reports object-space velocity |
| — | 3-seed CI caveat | Phase 1 reports per-seed CI95; downstream/Phase 3 use example-level bootstrap CIs |

Remaining as documented (not code): the A/theory items (paper framing, quantitative H1 theorem); full category-balanced downstream re-weighting is partial (per-class near/far split is noisy on the synthetic probe and is described as a diagnostic, not a benchmark).

## Round 3 — final experimental recommendations

| # | Recommendation | Where |
|---|---|---|
| 1 | One unified sensitivity metric for all methods | `eval` computes `unified_sensitivity` (Dirac-embedding object-space adversarial) with median/p95/p99/max for **every** method; it is the principal column in Phase 1 (Jacobian/frame quantities are secondary) |
| 2 | Strengthen the empirical H1 frontier | `h1`: constrained frontier F(L, η) over **η ∈ {0.5,0.75,0.9,0.99}**, reports Inv+Orb *and* max(Inv,Orb), and which config attains each point; denser sweep |
| 3 | Within-family defect–sensitivity curves | `frontiers`: relaxed(ε) and Boltzmann(ε) orbit/invariance vs unified sensitivity |
| 4 | Complete soft-sort gap–temperature | `scaling`: 2-D (Δ, τ) — slope +0.54 near a tie, −0.06 away |
| 4 | Boltzmann temperature frontier + baselines | `frontiers`: recall/precision/symmetry-mass/mass-outside/entropy/cost across ε, with uniform / single-pose / finite-K / **ideal-stabilizer** baselines |
| 5,6 | Finite-K and grid-resolution studies | Phase 4 recall-vs-K; `frontiers` grid-resolution convergence of recall/precision/invariance/cost |
| 7 | Separate intrinsic behavior from grid artifacts | `frontiers` grid-resolution sweep shows the finite-frame invariance defect shrinking as the grid densifies |
| 8 | Degeneracy-conditioned curves as main evidence | Phase 1 principal figures are `conditioned_*` vs normalized distance to Σ (p50/p95 bands) |
| 9 | Statistically robust scaling fits | `scaling` reports slope + bootstrap CI + n; fits over independent objects |
| 10 | Real-data Σ connection | Phase 3: full eigengap distribution, fraction below **{0.02,0.05,0.1,0.2}**, category-stratified, per-object sensitivity vs 1/eigengap correlation |
| 11 | Mixture distributional effects | `h5`: p95/p99 tail transitions (sharp), not just the near-linear failure rate |
| 12 | Downstream: class-balance + joint reporting | `downstream`: class-balanced near/far-Σ accuracy, paired bootstrap CIs, trained linear probe; states invariance & task jointly (no-canon can have competitive raw accuracy) |
| 13 | Temporal controls | Phase 6: frame- AND object-space velocity; polar-projection jump; documented sensor noise |
| 14 | MD17 strengthen-or-demote | **Demoted**: Phase 5 reports fraction near Σ = 0 and verdict `NEGATIVE TRANSFER` — presented as a null/negative-transfer result |
| 15 | Compute–quality frontiers | `eval` logs time/mem/#poses; `frontiers` plots recall-vs-cost, Phase 4 logs cost per K |
| 16 | Uncertainty in the main results | Phase 1 per-seed CI95 in the headline table; downstream/Phase 3 example-level bootstrap CIs |

## New commands
`python -m stabench.run {h5,h1,scaling,downstream,frontiers}` — all included in
`make benchmark` and `make all-phases`.
