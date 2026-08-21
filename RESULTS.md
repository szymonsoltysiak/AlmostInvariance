# Stable Approximate Canonicalization — Experiments & Findings

A summary of the `stabench` benchmark: what each experiment does, what it
measures, and what the results show.  Numbers are from a full `make all-phases`
run (seeds 0–2 where noted, RTX 6000 Ada) and reflect **all three improvement
rounds** (`IMPROVEMENTS_ADDRESSED.md`): a unified sensitivity column, the H1
constrained frontier, within-family and Boltzmann-temperature frontiers, grid /
K studies, corrected scaling fits, class-balanced downstream, and a demoted
MD17.  Regenerate with `make all-phases`; raw outputs land in
`runs/<name>-<timestamp>/`.

## Background

No globally continuous canonicalization exists for these actions (topological
obstruction; Dym–Lawrence–Siegel 2024).  Five hypotheses:

| | Hypothesis | Evidence |
|---|---|---|
| **H1** | Nonzero joint floor on Inv+Orb at a fixed stability budget | Constrained frontier F(L, η) |
| **H2** | Driving defects → 0 raises tail sensitivity | Within-family sweeps + power law |
| **H3** | Instability concentrates near Σ | **Very strong** (slope ≈1/gap; real-data ρ=0.53) |
| **H4** | Relaxed → collapse; probabilistic → multimodality | Strong; multimodality *usefully* needs concentration, not recall |
| **H5** | Average-case cost ∝ mass near Σ | Mixture + real-data near-Σ fractions |

## Scoring
The **principal sensitivity** is a single unified metric — a Dirac-embedding,
gradient-free adversarial change of the canonical object at fixed input radius —
reported (median/p95/p99/max) for **every** method type so budgets are
comparable; Jacobian and frame-specific quantities are secondary.  Also:
invariance/orbit defects (empirical, with `estimator` tags); identity
preservation; distance to degeneracy (raw + normalized); frame rigidity; and for
distributions: per-sample vs mean-blur orbit, Wasserstein sensitivity, normalized
entropy, mode recall/precision, symmetry mass, valid coverage.  Compute (time,
memory, #poses, #group-evals) is logged.

---

## Phase 0 — Audit
Documents each legacy experiment's object type / discontinuity source /
on-orbit-invariance status, then re-measures with the corrected suite (per-layer
spectral norm ≠ network Lipschitz; ReLU is continuous).

## Phase 1 — Controlled synthetic (SO2, SO3, C3, S6), 3 seeds

**SO(3)** — unified sensitivity is the principal column:
| Method | Inv | Orbit | Unified sens p95 | Unified sens p99 | Identity |
|---|---|---|---|---|---|
| no-canon | 0.557 | ~0 | 1.0 | 1.0 | 1.0 |
| hard-pca | ~0 | ~0 | **3.88** | **11.1** | 1.0 |
| relaxed | ~0 | **0.293** | 0.99 | 1.33 | 0.756 |
| boltzmann | 4.7e-3 | 0.303 | **0.16** | 0.19 | 0.732 |
| finite-frame | 0.169 | 0.058 | 0.91 | **327** | 0.945 |

The unified p95/p99 split is informative: hard-PCA's p95 is modest (3.9) but its
p99 tail (11) reflects the rare eigenvector-flip direction; finite-frame's p99
(327) exposes occasional grid tie-breaking.  **Per-sample vs mean-blur orbit:**
boltzmann per-sample ≈1.5e-7 (faithful) vs mean-blur 0.30.

## Phase 2 — Loops, holonomy, refinement
Eigenvector endpoint dot **−1.0** (120 & 480 steps); C3 **4 tears/turn**; prism
hard-PCA **180°** jump vs relaxed collapse (|det|→4e-7).  Refinement verdict:
hard-PCA **`jump`** (0.362→0.362, quotient ↑8×), relaxed **`smooth`**.

## Phase 3 — Real scans (ModelNet40, 512 clouds, 40 categories)
Near-Σ fractions (normalized eigengap): **<0.02: 12.7 %, <0.05: 28.7 %, <0.1:
54 %, <0.2: 87 %**.  Hard-PCA per-object sensitivity vs 1/eigengap: **Spearman
0.53** (≈0 for others) — H3 on real data.  Category-stratified sensitivity in
`stratified.json`.

## Phase 4 — Pose ambiguity (symmetric solids)
Scored modulo the stabilizer (Chamfer).  Single-pose recovers exactly
**1/|Stab|** of equivalent poses.  Recall-vs-K tracks `min(1, K/|Stab|)`
(K=1→0.04, 24→0.74, 48→0.95).  Uniform baseline reaches recall 1.0 but symmetry
mass 0.05 — **recall alone is not multimodality**.

## Phase 5 — MD17 aspirin (demoted to a NULL result, rec #14)
Canonicalization stable (hard on-orbit 4.8e-7).  Force-continuity diagnostic:
**0 %** of sampled aspirin configs lie near Σ; Spearman(force sensitivity,
1/eigengap) ≈ +0.05.  **Verdict: NEGATIVE TRANSFER** — the aspirin trajectory has
too little near-degenerate mass for eigengap-conditioned instability to appear.
The synthetic and ModelNet40 evidence carry H3; MD17 is not affirmative support.

## Phase 6 — Temporal
Frame- and object-space velocity reported separately; documented sensor noise
(σ=0.005).  **Polar-decomposition probe:** the relaxed frame is smooth in
occlusion recovery (0.49, collapsed |det|≈7e-8), but projected back to SO(3) the
hidden pose jump reappears (**179.9°**).

---

## H1 — empirical constrained frontier (rec #2)
`F(L, η) = min(Inv+Orb : unified-sensitivity ≤ L, identity ≥ η)`, SO(3), dense
sweep (relaxed ε, Boltzmann ε, finite K, hard, no-canon):

| identity η | F(L≤5) | F(L≤10) | F(L≤20) |
|---|---|---|---|
| 0.5 | 0.28 | 0.19 | 0.19 |
| 0.75 | 0.52 | 0.19 | 0.19 |
| 0.99 | 0.52 | 0.27 | 0.27 |

At bounded sensitivity the achievable Inv+Orb has a **positive floor** for every
η (rising as identity tightens); Inv+Orb < 1e-3 requires sensitivity ≈ **41** (the
hard aligner).  This is an *empirical constrained frontier*, not a universal
lower bound.

## Scaling laws (rec #4, #9) — slope [bootstrap 95% CI], n=512
| relationship | slope |
|---|---|
| PCA sensitivity vs 1/eigengap | **1.066** [1.01, 1.14] |
| SO(2) sensitivity vs 1/‖m‖ | 0.892 [0.87, 0.92] |
| relaxed σ_min vs **orientation moment** | **+1.000** (collapse) |
| soft-sort vs 1/τ **near a tie** (Δ=0.02) | **+0.54** |
| soft-sort vs 1/τ **away** (Δ=0.3) | −0.06 |

Sensitivity diverges as **1/eigengap**.  Soft-sort obeys φ(Δ/τ): the 1/τ blow-up
appears only near a tie.

## Frontiers (rec #3, #4, #5, #7, #8)

**Boltzmann temperature frontier** (cube, |Stab|=24) — the useful axis is
valid-mode *concentration*, not recall:
| config | recall | precision | symmetry mass | norm. entropy |
|---|---|---|---|---|
| boltzmann ε=0.005 | 0.27 | 1.00 | **0.905** | 0.41 |
| boltzmann ε=0.02 | 1.00 | 0.12 | 0.154 | 0.98 |
| boltzmann ε=1.0 | 1.00 | 0.05 | 0.054 | 1.00 |
| uniform (baseline) | 1.00 | 0.05 | 0.052 | 1.00 |
| single-pose | 0.04 | 1.00 | 1.000 | 0.00 |
| finite(K=24) | 0.71 | 0.77 | 0.771 | 1.00 |
| **ideal-stabilizer** | 1.00 | 1.00 | 1.000 | 1.00 |

Low temperature concentrates on valid modes (mass 0.91) at the cost of coverage;
high temperature → uniform (mass 0.05, recall 1.0 but useless).

**Grid-resolution convergence** — the finite-group discretisation drives the
frame invariance defect and mode recall, and both converge as the grid densifies:
| grid | recall | invariance |
|---|---|---|
| 128 | 0.24 | 0.069 |
| 512 | 0.91 | 0.020 |
| 2048 | 1.00 | 0.004 |

So the finite/Boltzmann frame's residual invariance defect is largely a grid
artifact, not intrinsic non-equivariance.  Within-family defect-vs-sensitivity
curves and compute-quality plots are in `frontiers/figures/`.

## H5 — mixture (rec #11)
`P_α = (1−α)P_generic + α P_near-Σ`, SO(3) hard PCA: the **failure rate**
interpolates ~linearly (0.004 → 0.80) but the **p95/p99 sensitivity transitions
sharply** (4 → 1294) as the near-singular component enters the upper tail.
Combined with Phase 3's measured near-Σ mass this converts the worst-case
obstruction into a population cost.

## Downstream (rec #12) — diagnostic probe, class-balanced, joint reporting
| Method | consistency | acc near Σ (bal) | acc far Σ (bal) | trained probe |
|---|---|---|---|---|
| no-canon | 0.658 | 0.319 | 0.362 | 0.379 |
| hard-pca | 1.000 | 0.390 | 0.444 | 0.345 |
| relaxed | 1.000 | **0.181** | 0.279 | 0.276 |

Canonicalization restores rotation **consistency** (1.0 vs no-canon 0.66); it does
not necessarily raise raw accuracy (no-canon is competitive) — invariance and
task are reported jointly.  The relaxed method's class-balanced accuracy drops
most near Σ (0.18) — collapse discards class information.

---

## Overall conclusion

The four failure modes are separately observable and quantitatively
characterised:

1. **Tearing** — hard: unified p99 tail, refinement `jump`, 180° flips.
2. **Sensitivity blow-up near Σ** — power law **≈1/eigengap** (slope 1.07); real-data Spearman 0.53.
3. **Geometric collapse** — relaxed: off-orbit 0.29, σ_min ∝ orientation-moment (+1), polar-revealed 180° jump, class-balanced accuracy loss near Σ.
4. **Multimodal uncertainty** — probability frames are useful only when mass **concentrates** on valid stabilizer modes (Boltzmann ε=0.005 symmetry mass 0.91 vs uniform 0.05 at equal recall).

Per H1, at any bounded sensitivity budget the achievable Inv+Orb has a positive
floor (rising with the identity constraint); per H5, the population cost is set by
the mass near Σ.  These are properties of the **evaluated constructions** under
the obstruction, not a proof that these phenomena exhaust every method.

### Reading the tables
- **Unified sensitivity** (p95/p99) is the one metric comparable across all methods.
- Boltzmann/finite "Orbit" is the **mean-blur**; per-sample orbit ≈0 (faithful).
- The finite/Boltzmann invariance defect is largely a **grid artifact** (converges with resolution).
- Random FD can underestimate near-Σ sensitivity — hence the unified adversarial metric and the p99 tail.
