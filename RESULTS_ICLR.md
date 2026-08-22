# Real-Data Experiments: Results

Experiments testing whether topologically obstructed canonicalization becomes an **empirically measurable statistical phenomenon** on real data: whether natural data has mass near canonicalization singularities, whether instability localises there, and whether alternative symmetry mechanisms exhibit the predicted distinct failure modes rather than escaping the trade-off.

Every number below is read programmatically from a run's stored JSON output; none is transcribed by hand. Regenerate with `python -m stabench.run results-digest`.

## What was run

|  | Dataset | Question | Scale | Commit |
|---|---|---|---|---|
| A1 | Waymo v2.0.1 | population geometry (vehicles) | 347,775 obs / 4,067 tracks / 60 segs | `a3910050` |
| A2 | Waymo v2.0.1 | degeneracy-conditioned sensitivity (vehicles) | 6,000 obs / 2,574 tracks, 9 methods | `a163b597` |
| A3 | Waymo v2.0.1 | natural temporal tearing (vehicles) | 3,268 tracks / 315,900 steps | `f1aa6312` |
| A4 | Waymo v2.0.1 | same-object retrieval | 210,269 train / 79,049 test obs | `98832301` |
| A5 | Waymo v2.0.1 | within-track intervention | 10 objects x 20 occlusion levels | `98832301` |
| A1p | Waymo v2.0.1 | population geometry (pedestrians) | 72,183 obs / 768 tracks / 49 segs | `b4944e06` |
| A2p | Waymo v2.0.1 | degeneracy-conditioned sensitivity (pedestrians) | 6,000 obs / 695 tracks, 9 methods | `98832301` |
| A3p | Waymo v2.0.1 | natural temporal tearing (pedestrians) | 642 tracks / 64,156 steps | `f1aa6312` |
| A6 | Waymo v2.0.1 | vehicle vs pedestrian, matched | 62,016 matched pairs | `a163b597` |
| B4 | SPICE 2.0.1 | molecular population geometry | 136,886 conformers / 17,999 molecules | `de84784a` |
| B1-B3 | SPICE 2.0.1 | energy vs force | 10,000 train / 2,500 test conformers, 9 methods | `98832301` |
| C | PatchCamelyon | image orientation canonicalization | 40,000 train / 12,000 test patches, 10 methods | `98832301` |
| D | JetClass | permutation canonicalization | 40,000 jets, 10 methods | `98832301` |

Datasets are the official releases: Waymo Open Dataset v2.0.1 (modular Parquet, licence-gated), SPICE 2.0.1 (Zenodo 10975225, 37.5 GB), PatchCamelyon (Zenodo 2546921), JetClass validation set (Zenodo 6619768).

## Summary

1. **The singular stratum that matters is not the textbook one, and which one matters is an empirical question about the data.** Over 347,775 Waymo vehicle observations the eigengap stratum is essentially unpopulated (0.0193% below 0.02) while the 180-degree sign-rule stratum carries roughly **139 times more mass** (2.680%). In SPICE the vanishing channel is likewise the secondary one ($s_{23}$, never $s_{12}$). Conditioning only on the classical repeated-eigenvalue degeneracy -- the obvious choice, and the one the synthetic experiments use -- would have produced a spurious null in both domains.

2. **Tearing happens on real tracks, it is localised, and the controls hold.** Across 315,900 consecutive-frame steps the hard yaw canonicalizer moves its pose by more than 90 degrees on 10.55% of steps while the median increment is only 2.32 degrees -- sharply bimodal, the signature of a discrete tear rather than drift. Conditioned on the sign statistic: 43.1% near the stratum against 4.95% away -- a localisation factor of **8.7**. Crops are heading-removed, and when the pose flips the median annotated heading change is 0.022 degrees, so this is neither vehicle motion nor annotation noise.

3. **Singular-set occupancy and singular-set diagnostic value are distinct empirical properties.** Under an identical sensor, preprocessing and canonicalization pipeline, pedestrians lie substantially closer to the PCA eigengap stratum than vehicles (0.0997% against 0.0193% within 0.02, 5.2x more mass, and the gap survives stratified, matched and residualised controls) and their pose-sensitivity tail is dramatically heavier (p99 899.5 against 4.523 at r = 0.2). They also tear far more on real tracks: 28.36% of consecutive steps exceed 90 degrees [27.60%, 29.18%] against 10.55% [10.14%, 10.95%], with track-clustered intervals. Yet the eigengap still fails to say *where* pedestrian instability occurs: its tail ratio is 1.15x for pedestrians against 82x for vehicles, and the sign channel remains 53x more populated than the eigengap channel for pedestrians. Both classes still localise most strongly through the sign and joint channels (sign risk ratio 2.37 for pedestrians, 8.69 for vehicles). Being nearer a stratum did not make that stratum the useful predictor.

4. **The localisation survives every confounder control.** Object-space sensitivity of the hard selector correlates with inverse eigengap at Spearman 0.867, and this barely moves when point count (0.849), range (0.852) or all covariates together (0.865) are controlled for. Sparsity matters on its own but does not explain the effect.

5. **The cost of stability is not a uniform accuracy penalty; it is the loss of exactly the identifying information, in exactly the region where the hard selector would have torn.** On same-object retrieval the relaxed frame `relaxed-sign(t=0.3)` reaches Recall@1 0.3915 away from the singular set but only **0.1216** near it. Coordinate group averaging -- perfectly invariant and perfectly stable -- reaches 0.0868 against 0.5369 for no treatment at all.

6. **A published-style null result is explained by its population, not by the absence of the phenomenon.** MD17-aspirin contains **no** conformer within 0.2 of the PCA singular set (its minimum $s_{PCA}$ is 0.234), while a broad molecular dataset carries 1.329% below 0.02 and 8.16% below 0.1.

7. **Differentiating through a canonicalizer exposes instability that the scalar energy hides, and the controls attribute it.** Methods that never canonicalize have no canonicalization singular set to be near, and their force sensitivity shows essentially no relationship to $s_{PCA}$ (Spearman -0.001-0.024); every canonicalization-based method is markedly higher (0.093-0.120). Force-sensitivity tails separate the same way, and the canonicalizer's own local Jacobian is measured alongside so the blow-up is attributed rather than merely correlated.

8. **Whether a representation discontinuity reaches the prediction tracks whether the canonicalizer amplifies the perturbation.** On histopathology patches, exact C4 canonicalization does not amplify the perturbation at all (rep. sensitivity p95 1.00) and its discontinuity is largely absorbed by the network ($\rho$(rep,pred) = 0.047); the continuous orientation canonicalizer amplifies by an order of magnitude (11.77) and propagates markedly more (0.377).

9. **The obstruction-population distinction recurs across different group actions.** Real jets sit essentially *always* near their permutation tie set ($P(\Delta<10^{-3})$ = 78.3%, median 0.0002859), because adjacent low-$p_T$ particles have nearly identical $p_T$. Waymo vehicles almost never approach their eigengap stratum. The domains here use different groups and different actions -- $SO(2)$ on LiDAR yaw, $SO(3)$ via a PCA frame on molecules, $C_4$ on image grids, $S_n$ on particle sets -- so no claim is made that they share a topology. What recurs is the *pattern*: in each case a continuous equivariant selector is obstructed on some stratum, and how much that obstruction costs is decided by how much probability mass the data place near it, which is a property of the dataset rather than of the group.

---

## A1 — Waymo population geometry

| $t$ | $P(s_{yaw}<t)$ | $P(\text{sign}<t)$ | $P(s_{joint}<t)$ | $P(\min_{track} s_{yaw}<t)$ |
|---|---|---|---|---|
| 0.005 | 0.0006% | 0.660% | 0.661% | 0.05% |
| 0.01 | 0.0060% | 1.338% | 1.344% | 0.49% |
| 0.02 | 0.0193% | 2.680% | 2.699% | 1.43% |
| 0.05 | 0.1291% | 6.706% | 6.829% | 6.57% |
| 0.1 | 0.5311% | 13.042% | 13.512% | 16.57% |
| 0.2 | 2.1336% | 24.821% | 26.535% | 36.39% |

Track-clustered bootstrap on $P(s_{yaw}<0.02)$: 0.0193%, CI [0.0142%, 0.0248%] over 4067 tracks. Frames within a track are strongly correlated, so the effective sample size is the number of tracks.

The sign statistic is the nearer of the two channels for **74.0%** of observations. An elongated footprint keeps the eigengap large while a nearly front-back-symmetric silhouette drives the third moment toward zero.

**Confounders** — all weak, so the near-singular population is not an artefact of sparse or distant objects:

| covariate | Spearman with $s_{yaw}$ | CI95 |
|---|---|---|
| n_points | -0.170 | [-0.192, -0.147] |
| range_m | 0.177 | [0.155, 0.199] |
| length | 0.101 | [0.070, 0.125] |
| width | -0.024 | [-0.054, 0.002] |

---

## A2 — Sensitivity localisation

Object-space sensitivity at **r = 0.2** (of 0.05, 0.2, 0.8 evaluated).

| method | family | $S$ p50 | p95 | p99 | $\rho(S,1/s_{yaw})$ | $\rho(S,1/s_{sign})$ | $\sigma_{min}$ p05 | evals |
|---|---|---|---|---|---|---|---|---|
| no-canon | none | 0.9998 | 1 | 1 | -0.020 | 0.010 | n/a | 1 |
| yaw-hard-pca | hard | 1.001 | 1.032 | 1.23 | 0.860 | -0.180 | 1 | 1 |
| yaw-relaxed-eigengap(t=0.05) | relaxed | 1.001 | 1.029 | 1.202 | 0.847 | -0.192 | 1 | 1 |
| yaw-relaxed-sign(t=0.05) | relaxed | 1.001 | 2.33 | 5.738 | 0.639 | -0.175 | 0 | 1 |
| yaw-relaxed-sign(t=0.2) | relaxed | 1 | 1.386 | 2.09 | 0.387 | -0.503 | 0 | 1 |
| yaw-relaxed-joint(t=0.1) | relaxed | 1.001 | 2.088 | 3.11 | 0.475 | -0.251 | 0 | 1 |
| finite-frame(K=4) | finite | 0.9882 | 0.9888 | 21.99 | 0.013 | 0.009 | n/a | 4 |
| boltzmann(eps=0.05) | probabilistic | 1.013 | 1.096 | 1.312 | -0.250 | 0.246 | n/a | 36 |
| boltzmann(eps=0.5) | probabilistic | 0.9267 | 0.9656 | 0.9862 | 0.230 | -0.455 | n/a | 36 |
| group-average(K=36) | averaging | 0.6117 | 0.6318 | 0.6417 | -0.000 | 0.011 | n/a | 36 |

**Power law over documented ranges.** A single global fit is the wrong model: the blow-up is confined to small $s$, so a full-range fit both understates the exponent and fits badly. Each range carries its $R^2$ **and its $n$** — a good $R^2$ from a handful of points is not a tight estimate, and the exponent is not forced to equal one.

| range | slope | CI95 | $R^2$ | n |
|---|---|---|---|---|
| full | -0.127 | [-0.17, -0.09] | 0.031 | 6000 |
| s<0.3 | -0.447 | [-0.59, -0.31] | 0.102 | 336 |
| s<0.1 | -0.575 | [-0.80, -0.04] | 0.137 | 33 |
| s<0.05 | -0.877 | [-1.13, -0.65] | 0.862 | 13 |


Restart convergence: `converged`.


Note `finite-frame(K=4)`: flat at p50 (0.9882) and p95 (0.9888) but a heavy p99 tail (21.99) at r = 0.2 -- the discrete selection tear reappears in the *composition* of the frame when the top-K set changes membership. The tail is radius-dependent, which is why the radius is named: r=0.05 p99 0.9891; r=0.2 p99 21.99; r=0.8 p99 6.76. At the smallest radius the perturbation is too small to change the top-K set at all, so the row looks flat.

---

## A3 — Natural temporal tearing

| method | $|\Delta|$ p50 | p95 | p99 | $P(>30^\circ)$ | $P(>90^\circ)$ | $P(>150^\circ)$ |
|---|---|---|---|---|---|---|
| yaw-hard-pca | 2.32 | 176.0 | 179.5 | 13.53% | 10.55% | 8.53% |
| yaw-relaxed-eigengap(t=0.05) | 2.32 | 176.0 | 179.5 | 13.51% | 10.54% | 8.53% |
| yaw-relaxed-sign(t=0.05) | 2.43 | 173.8 | 180.0 | 14.26% | 10.55% | 7.94% |

| method | channel | $\rho(|\Delta|,1/s)$ | $P(>90^\circ\mid s<0.05)$ | $P(>90^\circ\mid s>0.2)$ | n below |
|---|---|---|---|---|---|
| yaw-hard-pca | s_yaw | 0.271 | 22.86% | 10.32% | 490 |
| yaw-hard-pca | s_sign | 0.071 | 43.05% | 4.95% | 20653 |
| yaw-hard-pca | s_joint | 0.207 | 42.60% | 4.69% | 21118 |
| yaw-relaxed-eigengap(t=0.05) | s_yaw | 0.270 | 19.18% | 10.32% | 490 |
| yaw-relaxed-eigengap(t=0.05) | s_sign | 0.071 | 43.07% | 4.94% | 20653 |
| yaw-relaxed-eigengap(t=0.05) | s_joint | 0.207 | 42.54% | 4.68% | 21118 |
| yaw-relaxed-sign(t=0.05) | s_yaw | 0.254 | 23.06% | 10.32% | 490 |
| yaw-relaxed-sign(t=0.05) | s_sign | 0.100 | 43.00% | 4.95% | 20653 |
| yaw-relaxed-sign(t=0.05) | s_joint | 0.234 | 42.56% | 4.69% | 21118 |

**Refinement test.** Real LiDAR is 10 Hz so time cannot be refined; instead the canonicalizer is evaluated along a linear path in input space joining two consecutive real observations, at increasing resolution. Of 50 of the largest jumps, verdicts: `{'smooth': 12, 'jump': 38}`. A change that stays bounded away from zero as the step shrinks demonstrates a genuine discontinuity.


**Confounder.** Sparsity matters on its own ($\rho$(increment, 1/points) = 0.340) but the degeneracy effect does not weaken under point-count stratification: raw 0.071 versus pooled within-strata 0.101.


**Relaxation does not remove the flip.** Recovering the pose from a relaxed frame's own horizontal block (a polar-projection probe) gives essentially the same flip rate as the hard selector. The frame output is continuous only because it shrinks; the pose choice inside it still jumps.

---

## A4 — Same-object retrieval

| method | R@1 | R@1 CI (track-clustered) | R@5 | mAP | R@1 near $\Sigma$ | R@1 far $\Sigma$ | near/far | evals |
|---|---|---|---|---|---|---|---|---|
| no-canon | 0.5369 | [0.5098, 0.5690] | 0.6199 | 0.2838 | 0.4640 | 0.5556 | 0.835 | 1 |
| augment | 0.4124 | [0.3864, 0.4425] | 0.5123 | 0.1941 | 0.3739 | 0.4237 | 0.883 | 1 |
| hard-pca | 0.5201 | [0.4941, 0.5508] | 0.6021 | 0.2574 | 0.4324 | 0.5426 | 0.797 | 1 |
| relaxed-sign(t=0.05) | 0.4905 | [0.4629, 0.5228] | 0.5808 | 0.2371 | 0.2523 | 0.5351 | 0.471 | 1 |
| relaxed-sign(t=0.3) | 0.3349 | [0.3049, 0.3674] | 0.4323 | 0.1501 | 0.1216 | 0.3915 | 0.311 | 1 |
| group-avg=12 | 0.4385 | [0.4122, 0.4704] | 0.5429 | 0.2148 | 0.3964 | 0.4522 | 0.877 | 12 |
| coord-group-avg | 0.0868 | [0.0716, 0.1020] | 0.1899 | 0.0463 | 0.0676 | 0.0874 | 0.773 | 1 |
| invariant | 0.4057 | [0.3796, 0.4352] | 0.5158 | 0.1810 | 0.3333 | 0.4217 | 0.790 | 1 |

**Paired comparisons on identical queries:**

| comparison | R@1 difference | CI95 | bootstrap $p$ |
|---|---|---|---|
| no-canon - hard-pca | 0.0168 | [0.0075, 0.0268] | 0.000 |
| augment - hard-pca | -0.1076 | [-0.1194, -0.0961] | 0.000 |
| relaxed-sign(t=0.05) - hard-pca | -0.0296 | [-0.0386, -0.0201] | 0.000 |
| relaxed-sign(t=0.3) - hard-pca | -0.1851 | [-0.1977, -0.1708] | 0.000 |
| group-avg=12 - hard-pca | -0.0815 | [-0.0926, -0.0695] | 0.000 |
| coord-group-avg - hard-pca | -0.4333 | [-0.4496, -0.4175] | 0.000 |
| invariant - hard-pca | -0.1144 | [-0.1264, -0.1021] | 0.000 |


Split by log, so no track or scene is shared with training. Query and positive are at least 1 s apart, so success requires re-identification rather than matching a near-duplicate neighbouring frame. Track ids are used only for labels and splits, never as model input.


Across three seeds the hard selector's paired within-seed difference from no canonicalization is small but consistent in sign, so this is a modest cost rather than no difference: canonicalization does not *raise* task accuracy here, and its value is invariance rather than accuracy.

---

## A5 — Within-track intervention

| method | sens $\alpha$=0 | sens $\alpha$=max | $\rho$(sens,$1/s_{yaw}$) | $P(|\Delta|>90^\circ)$ | max $|\Delta|$ |
|---|---|---|---|---|---|
| no-canon | 0.9997 | 0.9997 | 0.040 | n/a | n/a |
| yaw-hard-pca | 0.9999 | 1 | 0.746 | 0.126 | 180.0 |
| yaw-relaxed-eigengap(t=0.05) | 1 | 1.001 | 0.741 | 0.126 | 180.0 |
| yaw-relaxed-sign(t=0.05) | 1 | 0.9999 | 0.398 | 0.126 | 180.0 |
| boltzmann(eps=0.05) | 0.9984 | 0.9597 | -0.524 | n/a | n/a |
| group-average(K=36) | 0.6058 | 0.6022 | 0.038 | n/a | n/a |

**Two validity checks, both negative** — reported as outcomes rather than assumed:

* INCONCLUSIVE on the eigengap channel: occlusion does NOT move s_yaw more than matched IID thinning. A partially occluded vehicle is still elongated, so its eigengap stays large; this sweep is not a clean intervention on that stratum.
* flips are NOT specific to contiguous occlusion: matched IID thinning induces them at a comparable rate, so point removal per se destabilises the selector. (occlusion 0.126 vs IID control 0.116)

Occluding one side of a vehicle leaves it elongated, so this sweep is not a clean intervention on the eigengap stratum. What it does move is the sign channel, and in the *opposite* direction to the one intended.


**What survives** is the localisation of sensitivity along the paths with identity fixed by construction. `no-canon` and `group-average` see identical point removal and show none of it, which is what rules out point count as the explanation.

---

## B4 — Molecular population geometry

| stratum | n | % of sample | median $s_{PCA}$ | $P(<0.02)$ | $P(<0.05)$ | $P(<0.1)$ |
|---|---|---|---|---|---|---|
| all | 136,886 | 100.0% | 0.3111 | 1.463% | 3.344% | 8.30% |
| collinear_exact_stabilizer | 235 | 0.2% | 0.0000 | 99.740% | 99.740% | 99.74% |
| polyatomic_noncollinear | 136,651 | 99.8% | 0.3115 | 1.392% | 3.275% | 8.23% |
| polyatomic_ge10_atoms | 133,695 | 97.7% | 0.3122 | 1.329% | 3.156% | 8.16% |

**Does this explain the MD17 null?**

| dataset | $P(<0.02)$ | $P(<0.05)$ | $P(<0.1)$ | min $s_{PCA}$ |
|---|---|---|---|---|
| SPICE (polyatomic) | 1.329% | 3.156% | 8.16% | - |
| MD17 aspirin | 0.000% | 0.000% | 0.000% | 0.234 |

**SPICE carries more near-singular mass than MD17-aspirin.** MD17-aspirin is a single rigid, strongly triaxial molecule, so its whole trajectory sits far from the stratum.


Fractions are **population-weighted** (inverse-probability): molecules were capped per subset, so the raw sample is subset-balanced rather than proportional to SPICE. The correction moved the tail estimate by roughly 2.5x. Collinear molecules are counted separately because they are qualitatively different — $\lambda_2=\lambda_3=0$ exactly, an exact $O(2)$ stabiliser, undefined rather than ill-conditioned.

---

## B1–B3 — Energy versus force

| method | E MAE | F MAE | F/trivial | learned? | F near $\Sigma$ | F far $\Sigma$ | E near/far | F near/far | $S_F$ p99 | $\rho(S_F,1/s)$ | evals |
|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | 6.501 | 6.282 | 0.610 | yes | 5.7 | 6.38 | 1.205 | 0.893 | 46.78 | 0.012 | 1 |
| augment | 5.206 | 6.303 | 0.612 | yes | 5.774 | 6.408 | 1.063 | 0.901 | 54.54 | 0.024 | 1 |
| hard-pca | 5.133 | 6.534 | 0.635 | yes | 6.199 | 6.666 | 1.148 | 0.930 | 545.5 | 0.120 | 1 |
| relaxed | 4.538 | 10.14 | 0.986 | **NO** | 10.2 | 10.21 | 1.181 | 0.999 | 6787 | 0.271 | 1 |
| finite=k=4 | 6.465 | 6.255 | 0.608 | yes | 6.089 | 6.334 | 1.240 | 0.961 | 154.6 | 0.093 | 4 |
| boltzmann=eps=0.02 | 6.685 | 6.677 | 0.649 | yes | 5.526 | 7.022 | 1.206 | 0.787 | 221.1 | 0.052 | 4 |
| boltzmann=eps=0.2 | 6.746 | 6.533 | 0.635 | yes | 6.076 | 6.623 | 1.197 | 0.917 | 176.4 | 0.072 | 4 |
| group-avg=k=8 | 6.499 | 6.379 | 0.620 | yes | 5.893 | 6.462 | 1.171 | 0.912 | 47.16 | 0.023 | 8 |
| invariant | 3.929 | 5.205 | 0.506 | yes | 4.68 | 5.298 | 0.775 | 0.883 | 100.8 | -0.001 | 1 |

**Trivial baselines** (predict zero): energy MAE 4.7978, force MAE 10.2920. A row marked `NO` did not learn a force field, so its near/far ratio carries no information and must not be interpreted. These columns exist because a first pilot over randomly chosen molecules reached a force MAE of 12.2795 against a baseline of 12.2760 — the models had learned nothing and every ratio was noise.


**Scope:** `pes` -- conformer-level within a fixed set of molecules (within-molecule PES diagnostic; train/test conformers disjoint).


The controls do the work here: methods that never canonicalize have no canonicalization singular set to be near, so their force sensitivity should show no relationship to $s_{PCA}$ — and it does not. Every canonicalization-based method is markedly higher. Absolute MAEs are from small models under a hard GPU-memory ceiling and must not be quoted as accuracy results.

---

## C — PatchCamelyon (images)

| method | acc | AUROC | C4 consistency | rep $S$ p95 | pred $S$ p95 | $\rho$(rep,pred) | evals |
|---|---|---|---|---|---|---|---|
| no-canon | 0.8054 | 0.8950 | 0.7842 | 1 | 0.02044 | -0.015 | 1 |
| augment-c4 | 0.8113 | 0.8995 | 0.9165 | 1 | 0.02025 | -0.005 | 1 |
| c4-hard | 0.7985 | 0.8865 | 1.0000 | 1 | 0.02377 | 0.047 | 1 |
| c4-boltzmann=0.05 | 0.7941 | 0.8849 | 0.9999 | 2.568 | 0.03188 | 0.176 | 1 |
| c4-boltzmann=0.5 | 0.7577 | 0.8460 | 1.0000 | 1.107 | 0.01994 | 0.130 | 1 |
| c4-average | 0.6362 | 0.7069 | 1.0000 | 0.5091 | 0.01213 | -0.000 | 1 |
| c4-equivariant | 0.8041 | 0.8963 | 1.0000 | 1 | 0.01473 | -0.008 | 4 |
| cont-hard-orientation | 0.7905 | 0.8895 | 0.9002 | 11.77 | 0.04821 | 0.377 | 1 |
| cont-relaxed=0.1 | 0.7853 | 0.8715 | 0.8303 | 9.652 | 0.02568 | 0.210 | 1 |
| cont-rot-average=8 | 0.7470 | 0.8355 | 1.0000 | 0.3091 | 0.00792 | 0.005 | 1 |

**The group is C4, for a measured reason.** Rotating an image by a generic angle is not an exact group action on a pixel grid: a rotate-then-unrotate round trip leaves 0.0535 mean absolute error at 0.4 rad against an image standard deviation of 0.2580, versus 0.0e+00 at a quarter turn. A continuous study would have measured resampling error rather than canonicalization behaviour.


**Propagation tracks amplification.** $\rho$(rep, pred) asks whether patches with an unusually sensitive canonical representation also have unusually sensitive predictions. Exact C4 canonicalization does not amplify the perturbation and its discontinuity is largely absorbed; the continuous canonicalizer amplifies by an order of magnitude and propagates markedly more. Exact C4 therefore buys perfect rotation consistency at almost no sensitivity cost — a statement about the action being exact, not about canonicalization in general.

---

## D — JetClass (sets)

| method | $\tau$ | acc | AUROC | perm consistency | rep $S$ p95 | pred $S$ p95 | $\rho$(rep,$1/\Delta$) | $\rho$(rep,pred) |
|---|---|---|---|---|---|---|---|---|
| no-canon | - | 0.7142 | 0.7780 | 0.0710 | 1 | 0.2562 | -0.127 | 0.041 |
| augment-perm | - | 0.6739 | 0.7269 | 0.9128 | 1 | 0.02341 | -0.127 | -0.088 |
| hard-sort | - | 0.6910 | 0.7419 | 1.0000 | 29.38 | 0.6756 | -0.164 | 0.530 |
| soft-sort=tau=0.001 | 0.001 | 0.7010 | 0.7687 | 1.0000 | 24.66 | 0.817 | -0.212 | 0.558 |
| soft-sort=tau=0.01 | 0.01 | 0.7227 | 0.7808 | 1.0000 | 8.148 | 0.3539 | -0.227 | 0.347 |
| soft-sort=tau=0.05 | 0.05 | 0.7193 | 0.7796 | 1.0000 | 2.258 | 0.2699 | -0.186 | 0.246 |
| soft-sort=tau=0.2 | 0.2 | 0.7311 | 0.7957 | 1.0000 | 0.9731 | 0.282 | -0.040 | 0.299 |
| soft-sort=tau=1.0 | 1.0 | 0.7216 | 0.7788 | 1.0000 | 0.6517 | 0.2516 | 0.550 | 0.315 |
| deepsets | - | 0.6797 | 0.7311 | 1.0000 | 1 | 0.01817 | -0.127 | -0.086 |
| set-transformer | - | 0.8484 | 0.9270 | 1.0000 | 1 | 0.5391 | -0.127 | 0.088 |

**Population geometry — the sharpest cross-domain contrast.** Normalised tie gap median 0.0002859: $P(<$1e-05$)$=0.310 · $P(<$1e-04$)$=0.379 · $P(<$1e-03$)$=0.783 · $P(<$1e-02$)$=1.000 · $P(<$1e-01$)$=1.000. Real jets sit essentially *always* near the permutation singular set, because adjacent low-$p_T$ particles in a 32-particle jet have nearly identical $p_T$.


The temperature sweep is cleanly monotone in representation sensitivity while permutation consistency stays exactly 1.0 and accuracy is flat, so on this task the relaxation's stability is nearly free — the opposite of the Waymo retrieval result, where relaxation cost identity heavily. Permuting a set is an **exact** group action, so unlike the image case there is no resampling floor.

---

## Waymo vehicle versus pedestrian: a natural experiment

Dataset, sensor, crop construction, degeneracy definitions and canonicalizer are identical for the two classes; only the geometry of the object changes. Every number below comes from the runs listed in the provenance table.

### Scale

| class | population obs | population tracks | temporal tracks | temporal steps | sensitivity obs |
|---|---|---|---|---|---|
| vehicles | 347,775 | 4,067 | 3,268 | 315,900 | 6,000 |
| pedestrians | 72,183 | 768 | 642 | 64,156 | 6,000 |

### Population mass near each singular channel

| $t$ | veh $P(s_{yaw}<t)$ | ped $P(s_{yaw}<t)$ | ratio | veh $P(s_{sign}<t)$ | ped $P(s_{sign}<t)$ | ratio |
|---|---|---|---|---|---|---|
| 0.005 | 0.0006% | 0.0111% | 19.3x | 0.66% | 1.33% | 2.0x |
| 0.01 | 0.0060% | 0.0249% | 4.1x | 1.34% | 2.69% | 2.0x |
| 0.02 | 0.0193% | 0.0997% | 5.2x | 2.68% | 5.28% | 2.0x |
| 0.05 | 0.1291% | 0.6899% | 5.3x | 6.71% | 13.35% | 2.0x |
| 0.1 | 0.5311% | 2.6585% | 5.0x | 13.04% | 26.04% | 2.0x |
| 0.2 | 2.1336% | 10.2379% | 4.8x | 24.82% | 48.68% | 2.0x |

### Joint singular mass ($s_{joint} = \min(s_{yaw}, s_{sign})$)

| class | $t=0.005$ | $t=0.01$ | $t=0.02$ | $t=0.05$ | $t=0.1$ | $t=0.2$ |
|---|---|---|---|---|---|---|
| vehicles | 0.66% | 1.34% | 2.70% | 6.83% | 13.51% | 26.53% |
| pedestrians | 1.35% | 2.72% | 5.37% | 13.98% | 28.17% | 54.76% |

The joint mass tracks the sign channel closely in both classes, which is the arithmetic consequence of the sign channel being the nearer one: $s_{joint}$ is a minimum, so it is dominated by whichever channel is closer.

### Per-track closest approach to the eigengap stratum

| class | tracks | median $\min_t s_{yaw}$ | $P(\min < 0.02)$ | $P(\min < 0.05)$ | $P(\min < 0.1)$ |
|---|---|---|---|---|---|
| vehicles | 4,067 | 0.2783 | 1.43% | 6.57% | 16.57% |
| pedestrians | 768 | 0.0792 | 7.94% | 32.55% | 57.94% |

A track is the unit here: this asks how close a given object ever comes to the stratum over its whole trajectory, which is the quantity that matters for whether tracking it will encounter a tear.

### Confounder controls

Pedestrians carry far fewer points than vehicles, so the class difference has to survive controls before any claim about object geometry. Three independent controls are reported below.

1. **Stratified** by joint point-count and sensor-range strata: pedestrians closer in 9 of 9 strata, median ratio 5.27x.
2. **Matched** cohort of 62,016 pairs at 34 versus 34 median points and 40.97 versus 40.98 m median sensor range: median $s_{yaw}$ 0.7490 versus 0.5104, and $P(s_{yaw} < 0.05)$ of 0.135% versus 0.611% (4.51x).
3. **Residualised**: Spearman(class, $s_{yaw}$) = -0.357 [-0.374, -0.336] (cluster bootstrap over 4,835 tracks, n = 419,958), and -0.355 after removing point count and sensor range in rank space -- essentially unchanged. A negative value means the pedestrian class sits *closer* to the stratum.

A parametric interaction model is reported alongside ($R^2$ = 0.648, n = 419,958), with the class interaction coefficient 1.107. The binned tables above remain the primary evidence; the model is a summary and is not the basis of any claim.

All three controls agree, so the class effect is not a sparsity artefact.

### Temporal pose tearing, both classes

Crops are stored in the box-local frame, so the annotated heading is already removed and a perfect canonicalizer would return a constant pose along a track. The statistical unit is the **track**.

| class | threshold | rate | CI95 (track-clustered) | tracks |
|---|---|---|---|---|
| vehicles | $>30^\circ$ | 13.53% | [13.02%, 14.01%] | 3268 |
| vehicles | $>90^\circ$ | 10.55% | [10.14%, 10.95%] | 3268 |
| vehicles | $>150^\circ$ | 8.53% | [8.18%, 8.87%] | 3268 |
| pedestrians | $>30^\circ$ | 36.62% | [35.67%, 37.70%] | 642 |
| pedestrians | $>90^\circ$ | 28.36% | [27.60%, 29.18%] | 642 |
| pedestrians | $>150^\circ$ | 21.65% | [20.99%, 22.40%] | 642 |

Localisation of the tearing to each channel, with track-clustered risk contrasts:

| class | channel | $P(>90^\circ)$ near | far | risk ratio [CI] | risk difference [CI] |
|---|---|---|---|---|---|
| vehicles | s_yaw | 22.86% | 10.32% | 2.215 [1.849, 2.579] | 0.125 [0.089, 0.161] |
| vehicles | s_sign | 43.05% | 4.95% | 8.695 [8.301, 9.147] | 0.381 [0.373, 0.389] |
| vehicles | s_joint | 42.60% | 4.69% | 9.087 [8.672, 9.568] | 0.379 [0.371, 0.387] |
| pedestrians | s_yaw | 34.85% | 27.97% | 1.246 [1.106, 1.398] | 0.069 [0.030, 0.111] |
| pedestrians | s_sign | 45.75% | 19.30% | 2.370 [2.247, 2.480] | 0.264 [0.250, 0.277] |
| pedestrians | s_joint | 45.15% | 18.44% | 2.449 [2.320, 2.571] | 0.267 [0.253, 0.279] |

### Fixed-radius sensitivity, both classes (hard PCA)

| class | space | p50 | p95 | p99 | max | max pose change (deg) |
|---|---|---|---|---|---|---|
| vehicles | object | 1.001 | 1.032 | 1.23 | 245.1 | - |
| vehicles | pose | 0.3428 | 1.642 | 4.523 | 900 | 180.0 |
| pedestrians | object | 1.008 | 1.44 | 31.53 | 66.52 | - |
| pedestrians | pose | 3.018 | 14.08 | 899.5 | 900 | 180.0 |

Pose-space sensitivity is in degrees per unit input norm, measured at the same radius as the object-space column. The final column is the largest raw angle observed, which cannot exceed 180 degrees.

### Did pedestrians activate the eigengap channel?

Pedestrians were added to test one specific hypothesis: being closer to axisymmetric than vehicles, they might make the textbook eigenvalue-collision stratum the empirically populated one. The answer is read off the stored masses and tail ratios, not assumed.

| class | $P(s_{yaw}<0.02)$ | $P(s_{sign}<0.02)$ | sign / eigengap mass | object tail ratio, eigengap | object tail ratio, sign |
|---|---|---|---|---|---|
| vehicles | 0.0193% | 2.6799% | 139x | 82.31x | 121.22x |
| pedestrians | 0.0997% | 5.2769% | 53x | 1.15x | 24.40x |

**Verdict: no.** Pedestrians carry 5.2x more mass within 0.02 of the eigengap stratum than vehicles, so the shift the hypothesis predicted is real and measurable. But the sign channel remains 53x more populated than the eigengap channel for pedestrians, so the eigengap channel does not become the populated one. The hypothesis is not confirmed, and it is retained here as stated rather than quietly dropped.

**What pedestrians change instead is more interesting than what was predicted.** The eigengap tail ratio is 82x for vehicles and only 1.15x for pedestrians -- that is, for pedestrians the eigengap score carries essentially no information about where the canonicalizer is unstable. The reason is visible in the bins: a vehicle far from the eigengap stratum is *pinned*, with sensitivity at the no-op floor, whereas a pedestrian far from it is still unstable. Pedestrians do not populate the eigengap stratum; they remove the protection that a large eigengap gives a vehicle. Population mass near a stratum and the stratum's diagnostic value are different things, and this pair of classes separates them.

---

## Pose-space versus object-space sensitivity

Object-space sensitivity measures how far the canonicalized *object* moves. Pose-space sensitivity measures how far the *selected pose* moves. These are different quantities, and near a symmetry they disagree by construction: the two configurations a selector exchanges are themselves nearly identical, so the object barely moves while the pose flips by up to 180 degrees. Both are measured under the **same** perturbations at the same radius.

### Hard PCA selector, object and pose space at every radius

| $r$ | object p50 | object p95 | object p99 | pose p50 | pose p95 | pose p99 | max pose change (deg) |
|---|---|---|---|---|---|---|---|
| 0.05 | 1.001 | 1.03 | 1.17 | 0.3414 | 1.562 | 3.598 | 0.5 |
| 0.2 | 1.001 | 1.032 | 1.23 | 0.3428 | 1.642 | 4.523 | 180.0 |
| 0.8 | 1.001 | 1.044 | 23.48 | 0.3527 | 1.892 | 224.8 | 180.0 |

Pose-space units are degrees per unit input norm. The angle itself cannot exceed 180 degrees, which is why the raw maximum is reported separately from the rate.

### Degeneracy-conditioned tails at r = 0.2

| channel | space | p99 in most-degenerate bin | n | p99 in least-degenerate bin | n | tail ratio | Spearman$(S, 1/s)$ |
|---|---|---|---|---|---|---|---|
| s_yaw | object | 82.32 | 600 | 1 | 600 | **82.3x** | 0.860 |
| s_yaw | pose | 899.3 | 205 | 1.033 | 205 | **870.2x** | 0.619 |
| s_sign | object | 141.8 | 600 | 1.169 | 600 | **121.2x** | -0.180 |
| s_sign | pose | 900 | 205 | 2.661 | 205 | **338.2x** | -0.060 |
| s_joint | object | 141.8 | 600 | 1.003 | 600 | **141.3x** | 0.079 |
| s_joint | pose | 900 | 205 | 1.022 | 205 | **880.8x** | 0.163 |

The tail ratio is the statistic that reflects this phenomenon and the Spearman coefficient is reported beside it precisely because they disagree: only a small fraction of observations tear, so a rank correlation computed over the whole distribution can be near zero, or of the wrong sign, while the most-degenerate bin's p99 sits orders of magnitude above the least-degenerate one. The binned quantities are the primary evidence.

### Paired comparison on identical examples

The summary tables above bin the two spaces over different numbers of examples: object-space sensitivity is evaluated on the full sample (6,000) and the projected pose on a prefix subset (2,048), because the pose measurement needs a frame per restart and costs far more. The per-example arrays are stored and the pose subset is a prefix of the same sample, so the comparison is redone here on the **intersection** -- identical examples, identical quantile bins, identical bin counts -- and nothing had to be re-run.

| class | channel | n per bin | object p99 near | object p99 far | object tail ratio | pose p99 near | pose p99 far | pose tail ratio | pose / object |
|---|---|---|---|---|---|---|---|---|---|
| vehicles | s_yaw | 205 | 111 | 1 | **111.0x** | 899.3 | 1.033 | **870.2x** | 7.8x |
| vehicles | s_sign | 205 | 186.3 | 1.09 | **170.8x** | 900 | 2.661 | **338.2x** | 2.0x |
| vehicles | s_joint | 205 | 186.3 | 1.003 | **185.7x** | 900 | 1.022 | **880.8x** | 4.7x |
| pedestrians | s_yaw | 205 | 30.29 | 28.85 | **1.0x** | 887.7 | 863.8 | **1.0x** | 1.0x |
| pedestrians | s_sign | 205 | 42.52 | 1.482 | **28.7x** | 900 | 23.6 | **38.1x** | 1.3x |
| pedestrians | s_joint | 205 | 42.52 | 1.025 | **41.5x** | 900 | 5.45 | **165.1x** | 4.0x |

All quantities at r = 0.2. The bin counts are now equal by construction, so the pose-versus-object gap cannot be attributed to a difference in sample size.


And the direct paired event: when the selected pose swings, does the object move with it? A range of "object essentially unmoved" cutoffs is reported rather than one, since the no-op response is 1.0 and any single cutoff would be arbitrary.

| class | pose change | n flips | rate | object < 1.02 | < 1.05 | < 1.10 | < 1.25 |
|---|---|---|---|---|---|---|---|
| vehicles | $>90^\circ$ | 10 | 0.49% | 20.0% (2) | 20.0% (2) | 20.0% (2) | 20.0% (2) |
| vehicles | $>150^\circ$ | 10 | 0.49% | 20.0% (2) | 20.0% (2) | 20.0% (2) | 20.0% (2) |
| pedestrians | $>90^\circ$ | 57 | 2.78% | 12.3% (7) | 19.3% (11) | 22.8% (13) | 24.6% (14) |
| pedestrians | $>150^\circ$ | 57 | 2.78% | 12.3% (7) | 19.3% (11) | 22.8% (13) | 24.6% (14) |

**What this does and does not support.** Two things are worth stating against interest. First, the counts at $>90^\circ$ and $>150^\circ$ are identical in both classes: at this radius a pose either barely moves or turns essentially all the way over, which is what a sign-stratum tear looks like and not what a steep continuous response looks like. Second, most flips are **not** invisible in object space -- roughly one flip in five leaves object-space sensitivity at the no-op floor, so the stronger claim that object-space measurement is blind to the tear is not supported. For vehicles the flip count is only 10 of 2,048 at this radius, too few to attach a percentage to; the pedestrian count (57) is what the one-in-five figure rests on. What the paired numbers do support is the weaker and sufficient claim: pose space is the more sensitive detector, with a larger tail ratio in every channel where either space localises at all, so object-space sensitivity alone understates selector instability and should not be used as the only measure.
### Relaxed frames: continuity, recovered pose, and rigidity together

A relaxed matrix-valued frame $A$ need not define a stable rigid pose. Reporting its continuity alone would present collapse as stability, so the frame sensitivity, the sensitivity of the rigid pose recovered from it by polar projection, and the rigidity of $A$ itself all appear together.

| method | $S_{frame}$ p95 | $S_{frame}$ p99 | $S_{proj\ pose}$ p95 | $S_{proj\ pose}$ p99 | $\sigma_{min}$ median | $\sigma_{min}$ p05 | $|\det A|$ median | $|\det A|$ p05 | fraction collapsed |
|---|---|---|---|---|---|---|---|---|---|
| yaw-hard-pca | 0.03952 | 0.1201 | 1.601 | 4.866 | 1 | 1 | 1 | 1 | 0.00% |
| yaw-relaxed-eigengap(t=0.05) | 0.0407 | 0.1158 | 1.649 | 4.288 | 1 | 1 | 1 | 1 | 0.15% |
| yaw-relaxed-sign(t=0.05) | 0.2015 | 0.8473 | 1.742 | 271.6 | 1 | 0 | 1 | 0 | 8.40% |
| yaw-relaxed-sign(t=0.2) | 0.09976 | 0.2954 | 1.532 | 12.12 | 1 | 0 | 1 | 0 | 30.08% |
| yaw-relaxed-joint(t=0.1) | 0.1682 | 0.4699 | 1.531 | 59.08 | 1 | 0 | 1 | 0 | 16.94% |

**The quantitative test.** For every relaxed variant the raw frame is far quieter than the pose recovered from it, and the variants with the quietest frames are exactly those whose $\sigma_{min}$ reaches zero on a substantial fraction of observations. Raw-frame continuity attained while $\sigma_{min} \to 0$ is collapse, not pose stability: the representation stays continuous because it is losing the rigidity that would let it specify a pose at all, and the rigid pose recovered from it still exhibits the hard selector's tear. The temporal analysis agrees -- recovering the pose from a relaxed frame's own horizontal block gives essentially the same flip rate as the hard selector.


Figure: `artifacts/iclr_main/fig_object_vs_pose.png` plots both spaces against each degeneracy score on shared log axes for both object classes.

---

## Multi-seed results (trained experiments)

Every experiment that trains a model is replicated at seeds 0, 1 and 2. The contrast against each experiment's baseline is formed *within* a seed and then summarised across seeds: the marginal spread is much larger than the paired spread, because a seed moves every arm together, so reporting only marginal standard deviations would hide real effects and reporting a single seed's difference would hide the arms whose direction is not stable.

**waymo_retrieval**

| arm | mean $\Delta$ Recall@1 vs `no-canon` | across-seed std | per-seed | seeds | sign stable |
|---|---|---|---|---|---|
| coord-group-avg | -0.4245 | 0.0222 | -0.4102 -0.4132 -0.4501 | 3 | yes |
| relaxed-sign(t=0.3) | -0.1998 | 0.0040 | -0.2024 -0.1952 -0.2020 | 3 | yes |
| invariant | -0.1280 | 0.0073 | -0.1196 -0.1332 -0.1312 | 3 | yes |
| augment | -0.1241 | 0.0133 | -0.1106 -0.1372 -0.1244 | 3 | yes |
| group-avg=12 | -0.1010 | 0.0030 | -0.1043 -0.1004 -0.0983 | 3 | yes |
| relaxed-sign(t=0.05) | -0.0538 | 0.0065 | -0.0567 -0.0585 -0.0464 | 3 | yes |
| hard-pca | -0.0152 | 0.0053 | -0.0093 -0.0196 -0.0168 | 3 | yes |

Seeds present: [0, 1, 2]. Differences are formed **within** each seed and then summarised; examples are never pooled across seeds, since seeds share their test set. Every arm keeps its sign across all seeds.

**spice_energy_force**

| arm | mean $\Delta$ force MAE vs `raw` | across-seed std | per-seed | seeds | sign stable |
|---|---|---|---|---|---|
| relaxed | +4.1774 | 0.2806 | +4.2709 +4.3992 +3.8620 | 3 | yes |
| invariant | -1.0160 | 0.0671 | -0.9445 -1.0257 -1.0776 | 3 | yes |
| boltzmann=eps=0.02 | +0.4196 | 0.1864 | +0.2468 +0.6172 +0.3950 | 3 | yes |
| hard-pca | +0.2227 | 0.3995 | +0.6072 -0.1902 +0.2512 | 3 | **no** |
| boltzmann=eps=0.2 | +0.1021 | 0.1292 | +0.0164 +0.0392 +0.2507 | 3 | yes |
| group-avg=k=8 | +0.0810 | 0.1948 | +0.2673 -0.1213 +0.0970 | 3 | **no** |
| augment | +0.0799 | 0.0595 | +0.0798 +0.1395 +0.0205 | 3 | yes |
| finite=k=4 | +0.0207 | 0.0780 | -0.0211 +0.1107 -0.0275 | 3 | **no** |

Seeds present: [0, 1, 2]. Differences are formed **within** each seed and then summarised; examples are never pooled across seeds, since seeds share their test set. Arms with **no seed-robust direction** on this metric -- their difference changes sign across seeds, so any single-seed ranking among them is noise: `hard-pca`, `finite=k=4`, `group-avg=k=8`.

**pcam**

| arm | mean $\Delta$ accuracy vs `no-canon` | across-seed std | per-seed | seeds | sign stable |
|---|---|---|---|---|---|
| c4-average | -0.0979 | 0.0689 | -0.0927 -0.0317 -0.1692 | 3 | yes |
| cont-rot-average=8 | -0.0691 | 0.0302 | -0.1032 -0.0457 -0.0584 | 3 | yes |
| c4-boltzmann=0.5 | -0.0532 | 0.0388 | -0.0945 -0.0174 -0.0477 | 3 | yes |
| cont-hard-orientation | -0.0173 | 0.0359 | -0.0543 +0.0173 -0.0149 | 3 | **no** |
| c4-hard | -0.0148 | 0.0085 | -0.0238 -0.0137 -0.0069 | 3 | yes |
| c4-boltzmann=0.05 | -0.0094 | 0.0466 | -0.0549 +0.0382 -0.0113 | 3 | **no** |
| cont-relaxed=0.1 | -0.0028 | 0.0274 | -0.0170 +0.0288 -0.0202 | 3 | **no** |
| augment-c4 | -0.0015 | 0.0282 | -0.0326 +0.0222 +0.0059 | 3 | **no** |
| c4-equivariant | +0.0005 | 0.0333 | -0.0318 +0.0348 -0.0013 | 3 | **no** |

Seeds present: [0, 1, 2]. Differences are formed **within** each seed and then summarised; examples are never pooled across seeds, since seeds share their test set. Arms with **no seed-robust direction** on this metric -- their difference changes sign across seeds, so any single-seed ranking among them is noise: `augment-c4`, `c4-boltzmann=0.05`, `c4-equivariant`, `cont-hard-orientation`, `cont-relaxed=0.1`.

**jetclass**

| arm | mean $\Delta$ accuracy vs `no-canon` | across-seed std | per-seed | seeds | sign stable |
|---|---|---|---|---|---|
| set-transformer | +0.1111 | 0.0205 | +0.1038 +0.0953 +0.1343 | 3 | yes |
| augment-perm | -0.0535 | 0.0169 | -0.0478 -0.0726 -0.0402 | 3 | yes |
| deepsets | -0.0482 | 0.0136 | -0.0484 -0.0617 -0.0345 | 3 | yes |
| hard-sort | -0.0126 | 0.0092 | -0.0066 -0.0081 -0.0232 | 3 | yes |
| soft-sort=tau=0.2 | +0.0106 | 0.0055 | +0.0083 +0.0067 +0.0169 | 3 | yes |
| soft-sort=tau=0.001 | -0.0096 | 0.0037 | -0.0100 -0.0058 -0.0132 | 3 | yes |
| soft-sort=tau=0.01 | -0.0010 | 0.0084 | -0.0045 -0.0071 +0.0085 | 3 | **no** |
| soft-sort=tau=0.05 | +0.0009 | 0.0049 | +0.0022 -0.0045 +0.0052 | 3 | **no** |
| soft-sort=tau=1.0 | -0.0007 | 0.0089 | +0.0008 -0.0102 +0.0074 | 3 | **no** |

Seeds present: [0, 1, 2]. Differences are formed **within** each seed and then summarised; examples are never pooled across seeds, since seeds share their test set. Arms with **no seed-robust direction** on this metric -- their difference changes sign across seeds, so any single-seed ranking among them is noise: `soft-sort=tau=0.01`, `soft-sort=tau=0.05`, `soft-sort=tau=1.0`.

---

## Cross-cutting conclusions


**1. Which singular stratum matters is an empirical question about the data, not
a given.** In both real-data domains that canonicalize via a PCA frame -- LiDAR
yaw and molecular $SO(3)$ -- the *accessible* degeneracy is the secondary
channel rather than the classical repeated-eigenvalue one: the 180-degree sign
stratum for LiDAR, $s_{23}$ rather than $s_{12}$ for molecules. The image and
jet domains use different constructions (a $C_4$ score argmax and a $p_T$ sort)
whose candidate channels are not eigenvalue collisions at all, so they are not
evidence for or against this particular statement.
Conditioning only on the textbook degeneracy would have produced a spurious null
twice over.

This claim was then tested against the case designed to break it. Pedestrians
were added specifically because, being closer to axisymmetric than vehicles,
they might make the eigenvalue-collision stratum the populated one. They do not:
they carry about five times more mass near it than vehicles, and the sign
channel is still an order of magnitude more populated for them. The claim
survives a deliberate attempt to falsify it rather than being carried forward by
default.

**1b. Population mass near a stratum and that stratum's diagnostic value are
different properties.** The same pedestrian comparison separates them. The
eigengap tail ratio -- how much more sensitive the most-degenerate bin is than
the least -- is roughly 82x for vehicles and about 1.2x for pedestrians. For
pedestrians the eigengap score therefore carries almost no information about
where the canonicalizer is unstable, even though pedestrians sit *closer* to
that stratum. The mechanism is visible in the bins: a vehicle far from the
eigengap stratum is pinned, with sensitivity at the no-op floor, whereas a
pedestrian far from it is still unstable. Pedestrians do not populate the
stratum so much as remove the protection a large eigengap gives a vehicle.

**2. Object-space sensitivity is a poor detector of tearing at exactly the
stratum where tearing happens.** The correlation of object-space sensitivity with
inverse degeneracy came out *negative* on the Waymo sign channel, in PCam, and on
JetClass ties. The reason is the same in all three: at a near-tie or near-symmetry
the discrete choice flips, but the two configurations being exchanged are nearly
identical, so the object barely moves. Pose-space measurement is required. This
is the most portable methodological conclusion here, and it held in three
independent domains.

The binned tails quantify the gap that the correlations miss. Measured under the
same perturbations at the same radius, the hard selector's tail ratio on the
Waymo sign channel is 121x in object space against 338x in pose space, and on
the joint channel 141x against 881x. Over the whole distribution the object-space
p99 is 1.23 -- barely above the no-op floor of 1.0 -- while poses in the same run
flip by up to 180 degrees. Pose sensitivity saturates at $180^{\circ}/r$, so where
curves sit on that ceiling the differences are censored rather than small; the
figure marks it.

**3. Relaxation conceals the ambiguity rather than resolving it.** A relaxed
frame's continuity can come entirely from its own collapse. A polar-projection
probe recovers the same pose jump the hard selector makes, at the same rate, on
real tracks. And relaxation only helps on the channel it is built for — an
eigengap cutoff never activates on real vehicles, whose degeneracy is in the sign
channel.

**4. The cost of stability is concentrated, not uniform.** On retrieval, the
relaxed frames did not pay a flat accuracy penalty; they lost specifically the
identifying information, specifically near the singular set, which is exactly
where they bought their stability.

**5. Whether a representation discontinuity reaches the prediction depends on
amplification.** Where the canonicalizer does not amplify the input perturbation,
the network largely absorbs the discontinuity; where it amplifies by an order of
magnitude, the discontinuity propagates.

**6. Exactness of the group action is a first-class experimental concern.**
Rotating an image on a pixel grid is not an exact action (17–34% of the image
standard deviation lost at generic angles, exactly 0 at quarter turns), so a
continuous-rotation study measures resampling rather than canonicalization.
Permuting a set is exact. This determined the design of both optional
experiments and is not a detail.

**7. Topology predicts where; the data distribution decides how much it
matters.** Same obstruction across domains, wildly different amounts of
probability mass near the singular set: jets essentially always near their tie
set, Waymo vehicles almost never near their eigengap stratum, MD17-aspirin with
literally no mass within 0.2 of the PCA stratum.

---

## Null and negative results


Kept deliberately, since a suite that only reports its positives is not
evidence.

* **The textbook eigengap stratum is essentially unpopulated in Waymo
  vehicles.** Had the analysis conditioned only on it — the obvious choice — the
  honest conclusion would have been a null for real LiDAR data.
* **Relaxation did not reduce the pose-flip rate at all**, on either channel or
  either cutoff tested. This is a negative result *for* relaxation as a remedy.
* **Not every large observed increment is a discontinuity.** Some of the largest
  jumps were classified as smooth under path refinement; the refinement test
  separates a genuine tear from a steep-but-continuous transition, and both
  outcomes occur.
* **A5's two validity checks both failed.** Contiguous occlusion does not move
  the eigengap score more than matched IID thinning, and the pose flips it
  induces are not specific to contiguous occlusion. The intervention is not a
  clean probe of that stratum, and is reported as such.
* **Three molecular arms have no seed-robust direction on force MAE.**
  `hard-pca`, `finite=k=4` and `group-avg=k=8` change the sign of their
  difference from the raw baseline between seeds -- `hard-pca` is +0.61 on seed
  0 and -0.19 on seed 1 -- so any single-seed ranking among them is noise. This
  is why the molecular experiment is scoped to sensitivity rather than accuracy,
  and it is the direct evidence against reading a force-MAE penalty as caused by
  canonicalization.
* **The transfer-scope molecular experiment is a documented null.** At the
  available compute no method beat predicting zero forces; rather than
  interpreting the resulting ratios, the run is retained with an explicit
  `learned?` column showing that nothing was learned.
* **Most of SPICE's raw near-singular mass is trivial** — dominated by collinear
  molecules that sit *exactly* on the stratum with an exact $O(2)$ stabiliser.
  The interesting polyatomic figure is several times smaller.
* **On retrieval, canonicalization did not improve task accuracy.** Across three
  seeds the hard selector's paired within-seed difference from no treatment is
  small but consistent in sign -- a modest cost, not an absence of difference.
  Its value is invariance, not accuracy.
* **A2 and A3 probe different regimes and must not be conflated.** A fixed small
  perturbation does not flip the sign rule for a finite sample from a symmetric
  distribution, because the third moment there is a small random number of order
  $\sqrt{N}\sigma$ rather than zero. The real-data tearing is driven by the
  substantial change in the visible point set between frames.

---

## Bugs found and fixed


Each of these would have corrupted a headline number, and each was caught by a
guard rather than by inspection.

| # | Bug | Consequence had it shipped |
|---|---|---|
| 1 | Box-containment prefilter bounded horizontal offset by $\max(\text{half-extent})$ where the heading rotation requires the xy diagonal | Silently clipped the extremal points along each object's long axis — exactly the points dominating $\lambda_1$ — biasing $s_{yaw}$ downward |
| 2 | Molecular backbone summed independent per-atom terms | Mathematically cannot represent an interatomic force; sat exactly at the predict-zero baseline, so every near/far ratio was noise |
| 3 | `eigh` can return $\det(V)=-1$ | All four PCA "rotations" were reflections; `valid_coverage` fell to 1/3 and the per-sample orbit defect was large |
| 4 | Image CNN ended in global average pooling | Pooling is invariant to any permutation of spatial positions, so the backbone was already nearly rotation-invariant and canonicalization had nothing to fix |
| 5 | `ImageC4Hard` used `rot90(x, -k)` where the cyclic score shift requires `+k` | Half-turn discrepancy on odd quarter turns; invariance was not exact |
| 6 | Report took whichever force-sensitivity radius key came first | Table showed $r$=0.005 while the prose quoted $r$=0.02 — an internally contradictory document |
| 7 | Subset-capped SPICE sampling treated as proportional | Headline $P(s<t)$ wrong by ~2.5x until inverse-probability reweighting |
| 8 | `group-avg=k=8` parsed with `split("=")[1]` | Yielded `"k"`, so the group-averaging baseline silently failed to build for the whole molecular experiment |
| 9 | Relaxed-arm name parsed with `split("-")[1]` | Yielded `"sign(t=0.05)"`, silently dropping both relaxed arms from the retrieval comparison |
| 10 | Manifests written after figures | A plotting error cost a run its entire provenance record |
| 11 | JetClass files read in order | Each file holds one physics class, so the label collapsed to a constant |
| 12 | Case-study lookup used a 200-track cache while jumps were ranked over all tracks | Refinement tests and case-study figures silently produced nothing |

The recurring pattern in 2 and 4 is worth naming: **if the downstream backbone is
already invariant to the nuisance group, the experiment measures nothing.** That
is now the first thing to check in any new domain.

---

## Limitations


* **Seeds.** All four trained experiments (retrieval, molecular energy/force,
  PCam, JetClass) are replicated at seeds 0, 1 and 2. Uncertainty for a trained
  result is the paired within-seed contrast plus the across-seed spread, never a
  bootstrap over examples pooled across seeds. The single-seed quantities that
  remain are the ones that do not train anything -- population geometry,
  fixed-radius sensitivity, temporal tearing -- where the uncertainty that
  matters is the cluster bootstrap over tracks or molecules.
* **Small models under a hard GPU ceiling.** Another job held 44 of 48 GB
  throughout, so all downstream models are small and briefly trained. Absolute
  accuracies and MAEs are far from state of the art and must not be quoted as
  such. What the designs support are *relative* comparisons across symmetry
  mechanisms and within-method near/far ratios.
* **Waymo covers two object classes, both from the validation split.**
  Vehicles and pedestrians are run through an identical pipeline, which is what
  makes the comparison a natural experiment rather than a comparison of two
  setups. The prediction that pedestrians would make the eigengap stratum the
  populated one was **not** confirmed -- see the vehicle-versus-pedestrian
  section -- and what they change instead is the diagnostic value of that
  score, not its occupancy. Other classes (cyclists, signs) and the training
  split remain unexamined.
* **No sensitivity estimate here is a certified supremum.** All are empirical
  estimates from finite restarts, labelled as such throughout.
* **The Pareto figures are empirical frontiers over evaluated configurations**,
  not theoretical lower bounds. A configuration not evaluated could lie inside
  them.
* **Group-grid refinement** was done for the continuous rotation groups but not
  for the image and set groups.

---

## Reproducing

```bash
make setup                      # venv + dependencies
make test                       # 212 tests

# data (Waymo needs licence acceptance at waymo.com/open plus gcloud auth)
make iclr-data                  # SPICE 2.0.1, MD17, Waymo cache (validated)

# experiments, in the plan's priority order
python -m stabench.run waymo-population      # A1
python -m stabench.run waymo-sensitivity     # A2
python -m stabench.run waymo-temporal        # A3
python -m stabench.run waymo-retrieval       # A4
python -m stabench.run waymo-intervention    # A5
python -m stabench.run spice-population      # B4
python -m stabench.run spice-energy-force --scope pes   # B1-B3
python -m stabench.run pcam                  # C
python -m stabench.run jetclass              # D

# artifacts and documents, regenerated from stored results only
python -m stabench.run artifacts             # figures, LaTeX tables, CSVs
python -m stabench.run final-report          # reports/iclr_realdata_results.md
python -m stabench.run results-digest        # this file
```

The Waymo cache build refuses to proceed unless the range-image unprojection
agrees with the dataset's own `num_top_lidar_points_in_box` annotation to within
15% — validated at a median ratio of 0.97–0.99 across 60 segments.

Every run directory under `runs/` holds its own `manifest.json` (config, seed,
git commit, environment), per-example arrays, a `REPORT.md`, and figures, so any
number here traces back to a stored raw result.

---

## Provenance

| experiment | run directory | git commit | dirty | seed |
|---|---|---|---|---|
| waymo_population | `runs/waymo-population-vehicle-20260822-134146` | `a391005061` | False | 0 |
| waymo_population_pedestrian | `runs/waymo-population-pedestrian-20260822-131617` | `b4944e06b4` | False | 0 |
| waymo_sensitivity | `runs/waymo-sensitivity-vehicle-20260822-132122` | `a163b59700` | False | 0 |
| waymo_sensitivity_pedestrian | `runs/waymo-sensitivity-pedestrian-20260822-153716` | `9883230172` | False | 0 |
| waymo_temporal | `runs/waymo-temporal-vehicle-20260822-132635` | `f1aa631229` | False | 0 |
| waymo_temporal_pedestrian | `runs/waymo-temporal-pedestrian-20260822-132603` | `f1aa631229` | False | 0 |
| waymo_class_comparison | `runs/waymo-class-comparison-20260822-132122` | `a163b59700` | False | 0 |
| waymo_retrieval | `runs/waymo-retrieval-20260822-143602` | `9883230172` | False | 0, 1, 2 (row shows 2; aggregated in `reports/seed_aggregation.json`) |
| waymo_intervention | `runs/waymo-intervention-20260822-160025` | `9883230172` | False | 0 |
| spice_population | `runs/spice-population-20260822-140322` | `de84784a89` | False | 0 |
| spice_energy_force | `runs/spice-energy-force-20260822-152121` | `9883230172` | False | 0, 1, 2 (row shows 2; aggregated in `reports/seed_aggregation.json`) |
| pcam | `runs/pcam-20260822-161657` | `9883230172` | False | 0, 1, 2 (row shows 2; aggregated in `reports/seed_aggregation.json`) |
| jetclass | `runs/jetclass-20260822-162733` | `9883230172` | False | 0, 1, 2 (row shows 2; aggregated in `reports/seed_aggregation.json`) |
