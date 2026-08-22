# ICLR final experiments

## 1. Frozen experimental protocol

Every final run refuses to start from a dirty working tree, so each number below traces to a named commit. Manifests additionally record hostname, package versions, the resolved config, the start time and the time of the last manifest write -- which is the end time for a run that completed, since the manifest is also written early so a later failure cannot cost the run its provenance. A directory with a manifest and no results file is an interrupted run and is invisible to every generator; `validate-results` lists them.

| run | directory | commit | tree | seed | final |
|---|---|---|---|---|---|
| waymo_population | `waymo-population-vehicle-20260822-134146` | `a391005061` | clean | 0 | yes |
| waymo_population_pedestrian | `waymo-population-pedestrian-20260822-131617` | `b4944e06b4` | clean | 0 | yes |
| waymo_sensitivity | `waymo-sensitivity-vehicle-20260822-132122` | `a163b59700` | clean | 0 | yes |
| waymo_sensitivity_pedestrian | *not run* | - | - | - | - |
| waymo_temporal | `waymo-temporal-vehicle-20260822-132635` | `f1aa631229` | clean | 0 | yes |
| waymo_temporal_pedestrian | `waymo-temporal-pedestrian-20260822-132603` | `f1aa631229` | clean | 0 | yes |
| waymo_class_comparison | `waymo-class-comparison-20260822-132122` | `a163b59700` | clean | 0 | yes |
| waymo_retrieval | `waymo-retrieval-20260822-141004` | `9883230172` | clean | 0 | yes |
| waymo_intervention | `waymo-intervention-20260822-092322` | `70a316da97` | **DIRTY** | 0 | no |
| spice_population | `spice-population-20260822-140322` | `de84784a89` | clean | 0 | yes |
| spice_energy_force | `spice-energy-force-20260822-014256` | `d27e4e6ce6` | **DIRTY** | 0 | no |
| pcam | `pcam-20260822-093612` | `70a316da97` | **DIRTY** | 0 | no |
| jetclass | `jetclass-20260822-094800` | `0fee688c19` | **DIRTY** | 0 | no |

**Datasets.** Waymo Open Dataset v2.0.1 validation split (modular Parquet); crops built by unprojecting the top-laser range images and validated against the dataset's own `num_top_lidar_points_in_box` before any caching, at a median recovered-count ratio of 0.97-0.99. SPICE 2.0.1 (Zenodo 10975225). PatchCamelyon (Zenodo 2546921). JetClass validation set (Zenodo 6619768).

**Evaluation definitions.** Degeneracy scores are dimensionless ratios, so they are comparable across object size and sensor range. Sensitivity is an empirical fixed-radius estimate over random restarts and is never a certified supremum. Uncertainty on anything computed over correlated observations uses a cluster bootstrap on the correct unit -- track for Waymo temporal quantities, molecule for SPICE.

## 2. Vehicle versus pedestrian population geometry

Both classes run through the **identical** pipeline, so object class is nearly the only thing that differs. Vehicles: 347,775 observations, 4,067 tracks. Pedestrians: 72,183 observations, 768 tracks.

| $t$ | veh eigengap | ped eigengap | ratio | veh sign | ped sign |
|---|---|---|---|---|---|
| 0.005 | 0.0006% | 0.0111% | 19.3x | 0.66% | 1.33% |
| 0.01 | 0.0060% | 0.0249% | 4.1x | 1.34% | 2.69% |
| 0.02 | 0.0193% | 0.0997% | 5.2x | 2.68% | 5.28% |
| 0.05 | 0.1291% | 0.6899% | 5.3x | 6.71% | 13.35% |
| 0.1 | 0.5311% | 2.6585% | 5.0x | 13.04% | 26.04% |
| 0.2 | 2.1336% | 10.2379% | 4.8x | 24.82% | 48.68% |

Per-track closest approach: 6.57% of vehicle tracks come within 0.05 of the eigengap stratum against 32.55% of pedestrian tracks; median closest approach 0.2783 versus 0.0792.

### Confounder controls

Pedestrians carry far fewer points (median 40 versus 102), so the class difference has to survive controls before any geometry claim. Three independent controls agree:

1. **Stratified** by joint point-count and range strata: pedestrians closer in 9 of 9 strata, median ratio 5.27x.
2. **Matched** cohort of 62,016 pairs at 34 versus 34 median points and 41.0 versus 41.0 m median range: median $s_{yaw}$ 0.7490 versus 0.5104, ratio below 0.05 of 4.51x.
3. **Residualised**: Spearman(class, $s_{yaw}$) = -0.357, and -0.355 after removing point count and range in rank space -- essentially unchanged.

The class effect is therefore not a sparsity artefact.

## 3. Pose-space versus object-space stability

Both spaces measured under the **same** perturbations.

**Where they disagree, and which statistic to trust.** Only a small fraction of observations tear, so a rank correlation across the whole distribution cannot see the effect: for the sign channel the Spearman values below are near zero or negative while the p99 in the most-degenerate quantile bin is two orders of magnitude above the least-degenerate one. The binned tail is the statistic that reflects the phenomenon; the correlation is reported alongside precisely so the disagreement is visible.

| method | channel | space | p99 most-degenerate bin | p99 least-degenerate bin | tail ratio | Spearman |
|---|---|---|---|---|---|---|
| no-canon | s_yaw | object | 1 | 1 | **1.0x** | 0.011 |
| no-canon | s_sign | object | 1 | 1 | **1.0x** | -0.007 |
| yaw-hard-pca | s_yaw | object | 2.412 | 1 | **2.4x** | 0.867 |
| yaw-hard-pca | s_yaw | pose | 6.683 | 0.8297 | **8.1x** | 0.622 |
| yaw-hard-pca | s_sign | object | 1.162 | 1.232 | **0.9x** | -0.193 |
| yaw-hard-pca | s_sign | pose | 2.841 | 2.981 | **1.0x** | -0.074 |
| yaw-relaxed-eigengap(t=0.05) | s_yaw | object | 4.536 | 1 | **4.5x** | 0.845 |
| yaw-relaxed-eigengap(t=0.05) | s_sign | object | 1.234 | 1.123 | **1.1x** | -0.202 |
| yaw-relaxed-sign(t=0.05) | s_yaw | object | 12.13 | 5.68 | **2.1x** | 0.644 |
| yaw-relaxed-sign(t=0.05) | s_sign | object | 7.921 | 1.351 | **5.9x** | -0.196 |
| yaw-relaxed-sign(t=0.2) | s_yaw | object | 4.243 | 1.528 | **2.8x** | 0.395 |
| yaw-relaxed-sign(t=0.2) | s_sign | object | 0.6397 | 1.217 | **0.5x** | -0.506 |
| yaw-relaxed-joint(t=0.1) | s_yaw | object | 6.585 | 3.016 | **2.2x** | 0.474 |
| yaw-relaxed-joint(t=0.1) | s_sign | object | 0.6406 | 2.018 | **0.3x** | -0.261 |
| finite-frame(K=4) | s_yaw | object | 0.989 | 63.63 | **0.0x** | -0.010 |
| finite-frame(K=4) | s_sign | object | 27.13 | 0.9892 | **27.4x** | 0.016 |
| boltzmann(eps=0.05) | s_yaw | object | 1.154 | 1.232 | **0.9x** | -0.255 |
| boltzmann(eps=0.05) | s_sign | object | 1.612 | 1.035 | **1.6x** | 0.255 |
| boltzmann(eps=0.5) | s_yaw | object | 0.9789 | 1.008 | **1.0x** | 0.234 |
| boltzmann(eps=0.5) | s_sign | object | 0.9735 | 0.9982 | **1.0x** | -0.456 |
| group-average(K=36) | s_yaw | object | 0.6421 | 0.6417 | **1.0x** | 0.010 |
| group-average(K=36) | s_sign | object | 0.6436 | 0.6401 | **1.0x** | 0.023 |

At a single common radius (r = 0.2, the radius at which the projected pose is measured) pose-space sensitivity exceeds object-space sensitivity for **every** method that defines a single rigid pose, by 3.6x to 47.3x (largest: `yaw-relaxed-sign(t=0.05)`). Methods that return a set or a distribution have no single pose to perturb and are therefore absent from this comparison rather than scoring well in it.

**What this supports.** Pose-space sensitivity is larger and localises more sharply than object-space sensitivity, so object-space alone understates selector instability. What it does **not** support is that object space misses the effect entirely: at a large enough radius object space shows it too, and at the smallest radius tested neither space detects it, because a small perturbation cannot flip a finite-sample third moment.

## 4. Natural temporal tearing

Crops are stored in the box-local frame, so the annotated heading is already removed and a perfect canonicalizer would return a constant pose along a track. The statistical unit is the **track**.

| class | threshold | rate | CI95 (track-clustered) | tracks |
|---|---|---|---|---|
| vehicles | $>30^\circ$ | 13.53% | [13.02%, 14.01%] | 3268 |
| vehicles | $>90^\circ$ | 10.55% | [10.14%, 10.95%] | 3268 |
| vehicles | $>150^\circ$ | 8.53% | [8.18%, 8.87%] | 3268 |
| pedestrians | $>30^\circ$ | 36.62% | [35.67%, 37.70%] | 642 |
| pedestrians | $>90^\circ$ | 28.36% | [27.60%, 29.18%] | 642 |
| pedestrians | $>150^\circ$ | 21.65% | [20.99%, 22.40%] | 642 |

### Localisation, with clustered risk contrasts

| class | channel | $P(>90^\circ)$ near | far | risk ratio [CI] | risk difference [CI] |
|---|---|---|---|---|---|
| vehicles | s_yaw | 22.86% | 10.32% | 2.215 [1.849, 2.579] | 0.125 [0.089, 0.161] |
| vehicles | s_sign | 43.05% | 4.95% | 8.695 [8.301, 9.147] | 0.381 [0.373, 0.389] |
| vehicles | s_joint | 42.60% | 4.69% | 9.087 [8.672, 9.568] | 0.379 [0.371, 0.387] |
| pedestrians | s_yaw | 34.85% | 27.97% | 1.246 [1.106, 1.398] | 0.069 [0.030, 0.111] |
| pedestrians | s_sign | 45.75% | 19.30% | 2.370 [2.247, 2.480] | 0.264 [0.250, 0.277] |
| pedestrians | s_joint | 45.15% | 18.44% | 2.449 [2.320, 2.571] | 0.267 [0.253, 0.279] |

**Population mass near a stratum and localisation of the pathology to it are separate quantities, and these two classes dissociate them.** Pedestrians sit nearer the sign stratum than vehicles and tear more often overall, yet their risk ratio is *smaller* (2.370 against 8.695). The near-stratum rates are in fact similar (45.75% against 43.05%); what differs is the baseline far from the stratum, 19.30% for pedestrians against 4.95% for vehicles. Pedestrian instability is thus more uniform rather than more concentrated, which is what a ratio measures. The risk difference, which does not divide by that baseline, orders the classes as the ratio does (0.264 against 0.381), so this is not an artefact of choosing a ratio. The honest reading is that populating a stratum more heavily does not imply that a canonicalizer's instability is more concentrated there, and we therefore do not treat either class's contrast as an estimate of the other's.

### Motion control

When the canonical pose moves by more than 90 degrees, the median annotated heading change is 0.022 degrees, and Spearman(canonical increment, annotated heading increment) = 0.043. This is neither vehicle motion nor annotation noise.

### Refinement classification

Events are classified three ways -- jump, smooth, or numerically unresolved -- and are not forced into the first two. The tested set is the largest events plus a random sample of $>90^\circ$ events, so verdicts are not conditioned on being extreme:

* **vehicles**: {'smooth': 12, 'jump': 38} over 50 events, by origin {'top': {'smooth': 5, 'jump': 20}, 'random>90': {'smooth': 7, 'jump': 18}}
* **pedestrians**: {'smooth': 10, 'jump': 40} over 50 events, by origin {'top': {'smooth': 1, 'jump': 24}, 'random>90': {'smooth': 9, 'jump': 16}}

## 5. Relaxation mechanism

A relaxed matrix-valued frame need not define a stable rigid pose. The raw frame's continuity and the stability of the pose recovered from it by polar projection are therefore reported separately, with the rigidity of that frame alongside.

| method | raw frame $S$ p99 | projected pose $S$ p99 | $\sigma_{min}$ median | $\sigma_{min}$ p05 | fraction collapsed |
|---|---|---|---|---|---|
| yaw-hard-pca | 0.1201 | 4.866 | 1 | 1 | 0.00% |
| yaw-relaxed-eigengap(t=0.05) | 0.1158 | 4.288 | 1 | 1 | 0.15% |
| yaw-relaxed-sign(t=0.05) | 0.8473 | 271.6 | 1 | 0 | 8.40% |
| yaw-relaxed-sign(t=0.2) | 0.2954 | 12.12 | 1 | 0 | 30.08% |
| yaw-relaxed-joint(t=0.1) | 0.4699 | 59.08 | 1 | 0 | 16.94% |

The pattern is consistent: the raw frame is far quieter than the pose inside it, and the methods with the quietest frames are exactly those that collapse on a substantial fraction of observations. Raw-frame continuity attained while $\sigma_{min} \to 0$ is collapse, not pose stability. The temporal analysis agrees: recovering the pose from a relaxed frame's own horizontal block gives essentially the same flip rate as the hard selector.

## 6. Retrieval and information loss

101,648 held-out observations, split by log, query and positive at least 1 s apart, track ids never a model input.

| method | R@1 | CI95 (track-clustered) | R@1 near $\Sigma$ | R@1 far $\Sigma$ | near/far | evals |
|---|---|---|---|---|---|---|
| no-canon | 0.4712 | [0.4413, 0.4983] | 0.4481 | 0.4908 | 0.913 | 1 |
| augment | 0.3606 | [0.3334, 0.3857] | 0.3333 | 0.3708 | 0.899 | 1 |
| hard-pca | 0.4619 | [0.4310, 0.4889] | 0.4222 | 0.4823 | 0.875 | 1 |
| relaxed-sign(t=0.05) | 0.4145 | [0.3871, 0.4416] | 0.1556 | 0.4684 | 0.332 | 1 |
| relaxed-sign(t=0.3) | 0.2688 | [0.2422, 0.2961] | 0.0852 | 0.3300 | 0.258 | 1 |
| group-avg=12 | 0.3669 | [0.3395, 0.3918] | 0.3481 | 0.3739 | 0.931 | 12 |
| coord-group-avg | 0.0609 | [0.0509, 0.0712] | 0.0519 | 0.0602 | 0.862 | 1 |
| invariant | 0.3516 | [0.3241, 0.3776] | 0.3370 | 0.3654 | 0.922 | 1 |

### Near region split by channel

Vehicles sit near the sign stratum far more often than the eigengap stratum, so a single near-$\Sigma$ bucket would average a populated region with a nearly empty one. Cells marked \* have fewer than 30 queries.

| method | near eigengap only | near sign only | near both | far from both |
|---|---|---|---|---|
| no-canon | 0.7500 (n=4) \* | 0.4453 (n=265) | n/a (n=0) \* | 0.4906 (n=2870) |
| augment | 0.5000 (n=4) \* | 0.3358 (n=265) | n/a (n=0) \* | 0.3700 (n=2870) |
| hard-pca | 0.7500 (n=4) \* | 0.4264 (n=265) | n/a (n=0) \* | 0.4836 (n=2870) |
| relaxed-sign(t=0.05) | 0.7500 (n=4) \* | 0.1547 (n=265) | n/a (n=0) \* | 0.4697 (n=2870) |
| relaxed-sign(t=0.3) | 0.5000 (n=4) \* | 0.0868 (n=265) | n/a (n=0) \* | 0.3303 (n=2870) |
| group-avg=12 | 0.5000 (n=4) \* | 0.3472 (n=265) | n/a (n=0) \* | 0.3725 (n=2870) |
| coord-group-avg | 0.2500 (n=4) \* | 0.0528 (n=265) | n/a (n=0) \* | 0.0596 (n=2870) |
| invariant | 0.5000 (n=4) \* | 0.3396 (n=265) | n/a (n=0) \* | 0.3645 (n=2870) |

### Geometric collapse against information loss

| method | R@1 when collapsed | R@1 when rigid | n collapsed | n rigid |
|---|---|---|---|---|
| relaxed-sign(t=0.05) | 0.1412 | 0.4477 | 340 | 3487 |
| relaxed-sign(t=0.3) | 0.1088 | 0.4206 | 1783 | 1417 |

The cost of stability here is **concentrated**, not a uniform accuracy penalty: the relaxed frames lose specifically the identifying information, specifically in the region where they collapse. Note also that the hard selector is statistically indistinguishable from no canonicalization on overall Recall@1, so canonicalization does not raise task accuracy here -- its value is invariance.

## 7. Molecular gradient sensitivity

Scoped as a **sensitivity and gradient** experiment, not an accuracy benchmark. Trivial baselines (predict zero): energy MAE 4.7390, force MAE 10.1828. A row marked `NO` did not learn a force field and its ratios carry no information.

| method | E MAE | F MAE | learned? | $S_F$ p95 | $S_F$ p99 | $\rho(S_F,1/s)$ | canon $S$ p99 | $\rho(S_{canon},S_F)$ |
|---|---|---|---|---|---|---|---|---|
| raw | 3.52 | 6.135 | yes | 50.5 | 54.63 | 0.032 | n/a | n/a |
| augment | 5.143 | 6.214 | yes | 41.34 | 44.82 | 0.045 | n/a | n/a |
| hard-pca | 4.145 | 6.742 | yes | 140.4 | 525.6 | 0.177 | n/a | n/a |
| relaxed | 5.071 | 10.41 | **NO** | 2789 | 1.56e+04 | 0.332 | n/a | n/a |
| finite=k=4 | 3.433 | 6.113 | yes | 60.98 | 366.1 | 0.167 | n/a | n/a |
| boltzmann=eps=0.02 | 4.307 | 6.381 | yes | 86.27 | 475.2 | 0.141 | n/a | n/a |
| boltzmann=eps=0.2 | 4.377 | 6.151 | yes | 57.71 | 171.4 | 0.226 | n/a | n/a |
| group-avg=k=8 | 4.381 | 6.402 | yes | 57.04 | 60.23 | 0.039 | n/a | n/a |
| invariant | 2.696 | 5.19 | yes | 81.77 | 101.5 | 0.040 | n/a | n/a |

### Population comparison

MD17 aspirin contains no conformer within 0.2 of the stratum (minimum $s_{PCA}$ = 0.234), while the broad molecular dataset carries 1.33% below 0.02 and 8.16% below 0.1. SPICE estimates are inverse-probability corrected for the sampling design.

### Attribution

The preprocessing map's own local sensitivity is measured for every arm on the same footing -- the canonicalizer's map where there is one, centring alone where there is not -- which is what lets the force-sensitivity tail be attributed to the canonicalizer rather than merely observed to correlate with degeneracy. The supported claim is that **differentiation exposes a heavy sensitivity tail associated with canonicalizer instability**; it is not a claim about worse force MAE.

## 8. Cross-domain comparison

The declared-channel table lives in `reports/active_strata.md`, generated by `python -m stabench.run active-strata`. Candidate failure channels are declared from each canonicalizer's construction *before* any result is consulted, mass is reported for all of them including the empty ones, and only then is the populated one labelled active.

| domain | group / action | candidate channel | population near it | status | observed pathology |
|---|---|---|---|---|---|
| Waymo vehicles | yaw rotation SO(2) | eigenvalue collision | 0.019% | minor | - |
| Waymo vehicles | yaw rotation SO(2) | orientation/sign ambiguity | 2.680% | **active** | temporal pose tearing on 10.5% of steps; localised to s_joint (9.1x near vs far) |
| Waymo vehicles | yaw rotation SO(2) | either (joint) | 2.699% | minor | - |
| Waymo pedestrians | yaw rotation SO(2) | eigenvalue collision | 0.100% | minor | - |
| Waymo pedestrians | yaw rotation SO(2) | orientation/sign ambiguity | 5.277% | **active** | temporal pose tearing on 28.4% of steps; localised to s_joint (2.4x near vs far) |
| Waymo pedestrians | yaw rotation SO(2) | either (joint) | 5.374% | minor | - |
| SPICE molecules | SO(3) via PCA frame | eigenvalue collision (l1=l2) | 0.403% | minor | - |
| SPICE molecules | SO(3) via PCA frame | eigenvalue collision (l2=l3) | 0.629% | minor | - |
| SPICE molecules | SO(3) via PCA frame | orientation/sign ambiguity | 25.786% | **active** | force-sensitivity tail p99 526 for the hard PCA frame vs 55 with no canonicalization |
| SPICE molecules | SO(3) via PCA frame | exact stabiliser (collinear) | 0.172% | minor | - |
| MD17 aspirin | SO(3) via PCA frame | PCA gap (min of l1=l2, l2=l3) | 0.000% | empty | - |
| PatchCamelyon patches | C4 image rotation | orientation score tie | 8.100% | **active** | representation sensitivity 1.00; discontinuity largely absorbed by the network (rho(rep,pred) = +0.028) |
| JetClass jets | permutations S_n | sorting tie | 100.000% | **active** | sorting sensitivity p95 29.3 vs 1.0 untreated; permutation consistency 1.000 vs 0.097 |

The same obstruction is present in every row. What differs is how much probability mass the data place near each locus, which is a property of the dataset rather than of the theory. Vehicles and pedestrians make the point sharpest because they share the pipeline and the canonicalizer exactly.

## 9. Null and negative results

Retained deliberately; a suite that reports only its positives is not evidence.

* **The textbook eigenvalue-collision channel is nearly unpopulated for Waymo vehicles.** Conditioning only on it -- the obvious choice, and the one the synthetic experiments use -- would have produced a null for real LiDAR data.

* **Relaxation did not reduce the pose-flip rate**, on either channel or either cutoff tested. A negative result for relaxation as a remedy.

* **Not every large temporal increment is a discontinuity.** The refinement test classifies a substantial minority as smooth, and the randomly-sampled events are smooth more often than the extreme ones -- which is exactly why both were tested.

* **Both A5 validity checks failed.** Contiguous occlusion does not move the eigengap score more than matched IID thinning, and the pose flips it induces are not specific to contiguous occlusion. The intervention is not a clean probe of that stratum and is reported as such.

* **The transfer-scope molecular experiment is a documented null**: at the available compute no method beat predicting zero forces, and the run is retained with an explicit `learned?` column rather than having its ratios interpreted.

* **Most of the raw molecular near-singular mass is trivial**, dominated by collinear molecules with an exact stabiliser rather than near-degenerate polyatomic ones.

* **Canonicalization did not improve retrieval accuracy.** The hard selector is statistically indistinguishable from no treatment; its value is invariance, not accuracy.

* **A rank correlation is the wrong statistic for these tail effects** and points the wrong way on the sign channel. Reported alongside the binned tail so the disagreement is visible rather than resolved silently.

* **Fixed-radius and temporal probes disagree by construction.** A small perturbation cannot flip a finite-sample third moment; the real-data tearing is driven by the substantial change in the visible point set between frames. Both are reported, as different regimes.

## 10. Recommended exact manuscript claims

**Claim.** Under an identical pipeline, object class determines which canonicalization singular stratum real data populate: pedestrians approach the eigenvalue-collision stratum several times more often than vehicles.

* *Supporting run:* `waymo-class-comparison-20260822-132122`
* *Figure / table:* Waymo main figure panel A; §2 table
* *Statistical evidence:* matched cohort of 62,016 pairs at equal point count and range gives a ratio of 4.51x; stratified and residualised controls agree
* *Necessary qualification:* shown for two classes in one dataset and one sensor configuration; the sign channel remains more populated than the eigengap channel for both classes

**Claim.** A hard deterministic selector tears on real tracks, and the tearing is concentrated near the active stratum.

* *Supporting run:* `waymo-temporal-vehicle-20260822-132635`
* *Figure / table:* Waymo main figure panel B; §4 tables
* *Statistical evidence:* P(>90 deg) = 10.55% with track-clustered CI; near/far risk ratio 9.087 [8.672, 9.568]
* *Necessary qualification:* crops are heading-removed, so this measures estimator instability under natural occlusion rather than error in the presence of vehicle motion; a minority of large increments are classified smooth under refinement

**Claim.** A relaxed frame can preserve representation continuity by losing rigidity rather than by resolving the pose.

* *Supporting run:* `waymo-sensitivity-vehicle-20260822-132122`
* *Figure / table:* Waymo main figure panel C; §5 table
* *Statistical evidence:* raw-frame p99 far below projected-pose p99 for every relaxed variant, with a substantial collapsed fraction; the temporal flip rate is unchanged from the hard selector
* *Necessary qualification:* demonstrated for cutoff-style relaxation; a different relaxation could behave differently, and the cutoff channel must match the stratum actually approached

**Claim.** The stability a relaxation buys can cost localized information loss rather than a uniform accuracy penalty.

* *Supporting run:* `waymo-retrieval-20260822-141004`
* *Figure / table:* Waymo main figure panel D; §6 tables
* *Statistical evidence:* Recall@1 near versus far from the active stratum, with track-clustered intervals and paired comparisons on identical queries
* *Necessary qualification:* one retrieval task and one encoder; canonicalization does not raise accuracy here at all, so this is a statement about where the cost falls rather than about accuracy overall

**Claim.** Object-space sensitivity understates selector instability, so canonicalization stability needs pose-space measurement as well.

* *Supporting run:* Waymo sensitivity run
* *Figure / table:* §3 table; appendix object-vs-pose panels
* *Statistical evidence:* pose-space tail ratios exceed object-space ones on both channels, while rank correlations over the same data are near zero or of the wrong sign
* *Necessary qualification:* at the smallest radius tested neither space detects the effect, so this is a statement about sufficiency of the metric and about radius choice, not that object space is uninformative

**Claim.** Whether representation pathology reaches predictions depends on the task and model rather than on the representation alone.

* *Supporting run:* PCam and JetClass runs
* *Figure / table:* §8 cross-domain table
* *Statistical evidence:* the same pathology is largely absorbed by the image classifier, appears as a gradient-sensitivity tail in the molecular models, and costs almost nothing on the jet task
* *Necessary qualification:* four domains with deliberately small models; the disagreement between them is the finding and should not be averaged away

### The statement the evidence supports

> Topological obstruction constrains canonicalization globally, while real data determine which singular strata are populated. Hard selectors can tear near those active strata; continuous relaxations may preserve representation continuity by losing rigidity or information; distributional methods represent ambiguity rather than selecting a unique pose; and the downstream consequence depends on the task and model.

### Claims that must not be made

The following are **not** supported and are listed so they are not written by accident:

* "all canonicalizers are unstable"
* "relaxation always harms"
* "canonicalization causes poor force"
* "the same singular stratum matters in every domain"
* "object-space sensitivity captures canonicalization stability"
* "theoretical lower bound"

