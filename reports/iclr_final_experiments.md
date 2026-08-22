# ICLR final experiments

## 1. Frozen experimental protocol

Every final run refuses to start from a dirty working tree, so each number below traces to a named commit. Manifests additionally record hostname, package versions, the resolved config, the start time and the time of the last manifest write -- which is the end time for a run that completed, since the manifest is also written early so a later failure cannot cost the run its provenance. A directory with a manifest and no results file is an interrupted run and is invisible to every generator; `validate-results` lists them.

| run | directory | commit | tree | seed | final |
|---|---|---|---|---|---|
| waymo_population | `waymo-population-vehicle-20260822-134146` | `a391005061` | clean | 0 | yes |
| waymo_population_pedestrian | `waymo-population-pedestrian-20260822-131617` | `b4944e06b4` | clean | 0 | yes |
| waymo_sensitivity | `waymo-sensitivity-vehicle-20260822-132122` | `a163b59700` | clean | 0 | yes |
| waymo_sensitivity_pedestrian | `waymo-sensitivity-pedestrian-20260822-153716` | `9883230172` | clean | 0 | yes |
| waymo_temporal | `waymo-temporal-vehicle-20260822-132635` | `f1aa631229` | clean | 0 | yes |
| waymo_temporal_pedestrian | `waymo-temporal-pedestrian-20260822-132603` | `f1aa631229` | clean | 0 | yes |
| waymo_class_comparison | `waymo-class-comparison-20260822-132122` | `a163b59700` | clean | 0 | yes |
| waymo_retrieval | `waymo-retrieval-20260822-143602` | `9883230172` | clean | 0, 1, 2 (row shows 2; aggregated in `reports/seed_aggregation.json`) | yes |
| waymo_intervention | `waymo-intervention-20260822-160025` | `9883230172` | clean | 0 | yes |
| spice_population | `spice-population-20260822-140322` | `de84784a89` | clean | 0 | yes |
| spice_energy_force | `spice-energy-force-20260822-152121` | `9883230172` | clean | 0, 1, 2 (row shows 2; aggregated in `reports/seed_aggregation.json`) | yes |
| pcam | `pcam-20260822-161657` | `9883230172` | clean | 0, 1, 2 (row shows 2; aggregated in `reports/seed_aggregation.json`) | yes |
| jetclass | `jetclass-20260822-162733` | `9883230172` | clean | 0, 1, 2 (row shows 2; aggregated in `reports/seed_aggregation.json`) | yes |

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

A relaxed matrix-valued frame need not define a stable rigid pose. The full table -- frame sensitivity, the sensitivity of the rigid pose recovered by polar projection, $\sigma_{min}$ and $|\det A|$ -- is in section 3; this section states the mechanism those numbers support.

**The mechanism.** For every relaxed variant the raw frame is far quieter than the pose recovered from it, and the variants with the quietest frames are exactly those whose $\sigma_{min}$ reaches zero most often. Raw-frame continuity attained while $\sigma_{min} \to 0$ is collapse, not pose stability: the representation stays continuous because it is giving up the rigidity that would let it specify a pose at all. The temporal analysis agrees -- recovering the pose from a relaxed frame's own horizontal block gives essentially the same flip rate as the hard selector, so relaxation did not remove the tear, it hid it inside a matrix that no longer describes a rotation.

**Collapse ordering** (fraction with $\sigma_{min} < 0.1$): `yaw-hard-pca` 0.00%; `yaw-relaxed-eigengap(t=0.05)` 0.15%; `yaw-relaxed-sign(t=0.05)` 8.40%; `yaw-relaxed-joint(t=0.1)` 16.94%; `yaw-relaxed-sign(t=0.2)` 30.08%. The hard selector is exactly rigid by construction and sits at zero. Within the sign family, where only the cutoff differs, the collapsed fraction grows with the cutoff as expected (8.40% at $t=0.05$ to 30.08% at $t=0.2$). Across families it is not a single ordered parameter -- the variants relax different channels -- so no monotonicity is claimed between them.

## 6. Retrieval and information loss

79,049 held-out observations, split by log, query and positive at least 1 s apart, track ids never a model input.

| method | R@1 | CI95 (track-clustered) | R@1 near $\Sigma$ | R@1 far $\Sigma$ | near/far | evals |
|---|---|---|---|---|---|---|
| no-canon | 0.5369 | [0.5098, 0.5690] | 0.4640 | 0.5556 | 0.835 | 1 |
| augment | 0.4124 | [0.3864, 0.4425] | 0.3739 | 0.4237 | 0.883 | 1 |
| hard-pca | 0.5201 | [0.4941, 0.5508] | 0.4324 | 0.5426 | 0.797 | 1 |
| relaxed-sign(t=0.05) | 0.4905 | [0.4629, 0.5228] | 0.2523 | 0.5351 | 0.471 | 1 |
| relaxed-sign(t=0.3) | 0.3349 | [0.3049, 0.3674] | 0.1216 | 0.3915 | 0.311 | 1 |
| group-avg=12 | 0.4385 | [0.4122, 0.4704] | 0.3964 | 0.4522 | 0.877 | 12 |
| coord-group-avg | 0.0868 | [0.0716, 0.1020] | 0.0676 | 0.0874 | 0.773 | 1 |
| invariant | 0.4057 | [0.3796, 0.4352] | 0.3333 | 0.4217 | 0.790 | 1 |

### Near region split by channel

Vehicles sit near the sign stratum far more often than the eigengap stratum, so a single near-$\Sigma$ bucket would average a populated region with a nearly empty one. Cells marked \* have fewer than 30 queries.

| method | near eigengap only | near sign only | near both | far from both |
|---|---|---|---|---|
| no-canon | 0.0000 (n=4) \* | 0.4612 (n=219) | n/a (n=0) \* | 0.5560 (n=3016) |
| augment | 0.0000 (n=4) \* | 0.3699 (n=219) | n/a (n=0) \* | 0.4234 (n=3016) |
| hard-pca | 0.0000 (n=4) \* | 0.4292 (n=219) | n/a (n=0) \* | 0.5441 (n=3016) |
| relaxed-sign(t=0.05) | 0.0000 (n=4) \* | 0.2511 (n=219) | n/a (n=0) \* | 0.5375 (n=3016) |
| relaxed-sign(t=0.3) | 0.0000 (n=4) \* | 0.1187 (n=219) | n/a (n=0) \* | 0.3926 (n=3016) |
| group-avg=12 | 0.2500 (n=4) \* | 0.3927 (n=219) | n/a (n=0) \* | 0.4526 (n=3016) |
| coord-group-avg | 0.0000 (n=4) \* | 0.0685 (n=219) | n/a (n=0) \* | 0.0879 (n=3016) |
| invariant | 0.0000 (n=4) \* | 0.3333 (n=219) | n/a (n=0) \* | 0.4214 (n=3016) |

### Geometric collapse against information loss

| method | R@1 when collapsed | R@1 when rigid | n collapsed | n rigid |
|---|---|---|---|---|
| relaxed-sign(t=0.05) | 0.2099 | 0.5207 | 262 | 3572 |
| relaxed-sign(t=0.3) | 0.1536 | 0.4948 | 1615 | 1641 |

The cost of stability here is **concentrated**, not a uniform accuracy penalty: the relaxed frames lose specifically the identifying information, specifically in the region where they collapse.

### Seed robustness (three seeds, paired within seed)


| method | mean $\Delta$ vs `no-canon` | across-seed std | per-seed | seeds | sign stable |
|---|---|---|---|---|---|
| coord-group-avg | -0.4245 | 0.0222 | -0.4102 -0.4132 -0.4501 | 3 | yes |
| relaxed-sign(t=0.3) | -0.1998 | 0.0040 | -0.2024 -0.1952 -0.2020 | 3 | yes |
| invariant | -0.1280 | 0.0073 | -0.1196 -0.1332 -0.1312 | 3 | yes |
| augment | -0.1241 | 0.0133 | -0.1106 -0.1372 -0.1244 | 3 | yes |
| group-avg=12 | -0.1010 | 0.0030 | -0.1043 -0.1004 -0.0983 | 3 | yes |
| relaxed-sign(t=0.05) | -0.0538 | 0.0065 | -0.0567 -0.0585 -0.0464 | 3 | yes |
| hard-pca | -0.0152 | 0.0053 | -0.0093 -0.0196 -0.0168 | 3 | yes |

Differences are formed **within** each seed and then summarised; examples are never pooled across seeds. Every arm keeps its sign across all seeds.

With three seeds the hard selector's cost relative to no canonicalization is small but **consistent in sign** rather than indistinguishable: a single seed's paired interval covers zero, while all three seeds place it on the same side. Canonicalization does not raise task accuracy here -- its value is invariance, and it is paid for.

The two costs are of different kinds, and the distinction is the result. A hard selector carries a **small but consistent overall task cost** (-0.0152 ± 0.0053 Recall@1 over 3 seeds, the same sign on each) while remaining useful far from the stratum. Strong relaxation carries a **large and localised information cost**: `relaxed-sign(t=0.3)` is -0.1998 ± 0.0040 overall -- an order of magnitude larger, and among the most seed-stable numbers in the suite -- and that loss is concentrated where the frame collapses, reaching Recall@1 0.0968 ± 0.0215 near the stratum against 0.3499 ± 0.0361 far from it. Relaxation does not spread a uniform penalty; it destroys the identifying information exactly where it stops being rigid.

## 7. Molecular gradient sensitivity

Scoped as a **sensitivity and gradient** experiment, not an accuracy benchmark. Trivial baselines (predict zero): energy MAE 4.7978, force MAE 10.2920. A row marked `NO` did not learn a force field and its ratios carry no information.

| method | E MAE | F MAE | learned? | $S_F$ p95 | $S_F$ p99 | $\rho(S_F,1/s)$ | canon $S$ p99 | $\rho(S_{canon},S_F)$ |
|---|---|---|---|---|---|---|---|---|
| raw | 6.501 | 6.282 | yes | 44.03 | 46.78 | 0.012 | 0.9974 | -0.111 |
| augment | 5.206 | 6.303 | yes | 50.63 | 54.54 | 0.024 | 0.9983 | 0.015 |
| hard-pca | 5.133 | 6.534 | yes | 133.4 | 545.5 | 0.120 | 397.9 | 0.256 |
| relaxed | 4.538 | 10.14 | **NO** | 2290 | 6787 | 0.271 | 166.5 | 0.841 |
| finite=k=4 | 6.465 | 6.255 | yes | 47.34 | 154.6 | 0.093 | 0.9981 | -0.017 |
| boltzmann=eps=0.02 | 6.685 | 6.677 | yes | 99.18 | 221.1 | 0.052 | 0.9973 | 0.047 |
| boltzmann=eps=0.2 | 6.746 | 6.533 | yes | 46.67 | 176.4 | 0.072 | 0.9983 | -0.052 |
| group-avg=k=8 | 6.499 | 6.379 | yes | 44.48 | 47.16 | 0.023 | 0.9983 | 0.025 |
| invariant | 3.929 | 5.205 | yes | 67.02 | 100.8 | -0.001 | 0.9981 | -0.020 |

### Seed robustness (three seeds, paired within seed)


| method | mean $\Delta$ vs `raw` | across-seed std | per-seed | seeds | sign stable |
|---|---|---|---|---|---|
| relaxed | +4.1774 | 0.2806 | +4.2709 +4.3992 +3.8620 | 3 | yes |
| invariant | -1.0160 | 0.0671 | -0.9445 -1.0257 -1.0776 | 3 | yes |
| boltzmann=eps=0.02 | +0.4196 | 0.1864 | +0.2468 +0.6172 +0.3950 | 3 | yes |
| hard-pca | +0.2227 | 0.3995 | +0.6072 -0.1902 +0.2512 | 3 | **no** |
| boltzmann=eps=0.2 | +0.1021 | 0.1292 | +0.0164 +0.0392 +0.2507 | 3 | yes |
| group-avg=k=8 | +0.0810 | 0.1948 | +0.2673 -0.1213 +0.0970 | 3 | **no** |
| augment | +0.0799 | 0.0595 | +0.0798 +0.1395 +0.0205 | 3 | yes |
| finite=k=4 | +0.0207 | 0.0780 | -0.0211 +0.1107 -0.0275 | 3 | **no** |

Differences are formed **within** each seed and then summarised; examples are never pooled across seeds. The following arms change sign across seeds and are therefore reported as having **no seed-robust direction** on this metric, whatever a single seed shows: `hard-pca`, `finite=k=4`, `group-avg=k=8`.

This is the single strongest reason the experiment is scoped to sensitivity rather than accuracy. Several canonicalized arms do not merely have small force-MAE differences from the raw baseline -- their differences **change sign** between seeds, so no direction can be claimed for them at this compute budget, and any single-seed ranking among them would be noise. What is seed-robust is that the invariant model is better than raw on every seed and that the relaxed arm is far worse on every seed, the latter being the arm that never beat predicting zero at all.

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
| SPICE molecules | SO(3) via PCA frame | orientation/sign ambiguity | 25.786% | **active** | force-sensitivity tail p99 546 for the hard PCA frame vs 47 with no canonicalization |
| SPICE molecules | SO(3) via PCA frame | exact stabiliser (collinear) | 0.172% | minor | - |
| MD17 aspirin | SO(3) via PCA frame | PCA gap (min of l1=l2, l2=l3) | 0.000% | empty | - |
| PatchCamelyon patches | C4 image rotation | orientation score tie | 8.175% | **active** | representation sensitivity 1.00; discontinuity largely absorbed by the network (rho(rep,pred) = +0.047) |
| JetClass jets | permutations S_n | sorting tie | 100.000% | **active** | sorting sensitivity p95 29.4 vs 1.0 untreated; permutation consistency 1.000 vs 0.071 |

The same obstruction is present in every row. What differs is how much probability mass the data place near each locus, which is a property of the dataset rather than of the theory. Vehicles and pedestrians make the point sharpest because they share the pipeline and the canonicalizer exactly.

### Did pedestrians activate the eigengap channel?

Pedestrians were added to test one specific hypothesis: being closer to axisymmetric than vehicles, they might make the textbook eigenvalue-collision stratum the empirically populated one. The answer is read off the stored masses and tail ratios, not assumed.

| class | $P(s_{yaw}<0.02)$ | $P(s_{sign}<0.02)$ | sign / eigengap mass | object tail ratio, eigengap | object tail ratio, sign |
|---|---|---|---|---|---|
| vehicles | 0.0193% | 2.6799% | 139x | 82.31x | 121.22x |
| pedestrians | 0.0997% | 5.2769% | 53x | 1.15x | 24.40x |

**Verdict: no.** Pedestrians carry 5.2x more mass within 0.02 of the eigengap stratum than vehicles, so the shift the hypothesis predicted is real and measurable. But the sign channel remains 53x more populated than the eigengap channel for pedestrians, so the eigengap channel does not become the populated one. The hypothesis is not confirmed, and it is retained here as stated rather than quietly dropped.

**What pedestrians change instead is more interesting than what was predicted.** The eigengap tail ratio is 82x for vehicles and only 1.15x for pedestrians -- that is, for pedestrians the eigengap score carries essentially no information about where the canonicalizer is unstable. The reason is visible in the bins: a vehicle far from the eigengap stratum is *pinned*, with sensitivity at the no-op floor, whereas a pedestrian far from it is still unstable. Pedestrians do not populate the eigengap stratum; they remove the protection that a large eigengap gives a vehicle. Population mass near a stratum and the stratum's diagnostic value are different things, and this pair of classes separates them.


**Seed stability of the absorption statistic (PCam).** Spearman(representation sensitivity, prediction sensitivity) -- near zero means the network masks the discontinuity rather than propagating it.

| method | mean | across-seed std | per-seed | seeds |
|---|---|---|---|---|
| c4-hard | +0.038 | 0.008 | +0.033 +0.034 +0.047 | 3 |
| cont-hard-orientation | +0.310 | 0.071 | +0.236 +0.317 +0.377 | 3 |
| cont-relaxed=0.1 | +0.177 | 0.029 | +0.156 +0.165 +0.210 | 3 |
The separation between the exact-C4 selector and the continuous-orientation selector keeps its sign and rough magnitude on every seed, so the contrast between absorbing and propagating is not a single-seed artefact.

**Seed stability of the sorting temperature sweep (JetClass).**

| method | rep sens p95 mean | std | per-seed | accuracy mean | accuracy std |
|---|---|---|---|---|---|
| hard-sort | 29.305 | 0.0844 | 29.33 29.21 29.38 | 0.7076 | 0.0152 |
| no-canon | 1.000 | 0.0000 | 1.00 1.00 1.00 | 0.7202 | 0.0077 |
| soft-sort=tau=0.001 | 24.750 | 0.1689 | 24.94 24.64 24.66 | 0.7106 | 0.0113 |
| soft-sort=tau=0.01 | 8.193 | 0.0431 | 8.23 8.20 8.15 | 0.7192 | 0.0053 |
| soft-sort=tau=0.05 | 2.251 | 0.0082 | 2.25 2.24 2.26 | 0.7211 | 0.0028 |
| soft-sort=tau=0.2 | 0.971 | 0.0025 | 0.97 0.97 0.97 | 0.7308 | 0.0048 |
| soft-sort=tau=1.0 | 0.650 | 0.0012 | 0.65 0.65 0.65 | 0.7195 | 0.0018 |
The order-of-magnitude fall in representation sensitivity across the sweep is reproduced on every seed to within a percent, while the accuracy differences between neighbouring temperatures are not even sign-stable across seeds. That combination is what supports calling the stability nearly free here: the stability gain is seed-robust and the accuracy cost is not distinguishable from zero.

## 9. Null and negative results

Retained deliberately; a suite that reports only its positives is not evidence.

* **The textbook eigenvalue-collision channel is nearly unpopulated for Waymo vehicles.** Conditioning only on it -- the obvious choice, and the one the synthetic experiments use -- would have produced a null for real LiDAR data.

* **Relaxation did not reduce the pose-flip rate**, on either channel or either cutoff tested. A negative result for relaxation as a remedy.

* **Not every large temporal increment is a discontinuity.** The refinement test classifies a substantial minority as smooth, and the randomly-sampled events are smooth more often than the extreme ones -- which is exactly why both were tested.

* **Both A5 validity checks failed.** Contiguous occlusion does not move the eigengap score more than matched IID thinning, and the pose flips it induces are not specific to contiguous occlusion. The intervention is not a clean probe of that stratum and is reported as such.

* **The transfer-scope molecular experiment is a documented null**: at the available compute no method beat predicting zero forces, and the run is retained with an explicit `learned?` column rather than having its ratios interpreted.

* **Three molecular arms have no seed-robust direction on force MAE.** `hard-pca`, `finite=k=4` and `group-avg=k=8` change the sign of their difference from the raw baseline between seeds, so any single-seed ranking among them is noise. This is why the molecular experiment is scoped to sensitivity rather than accuracy, and it is the direct evidence against reading a force-MAE penalty as caused by canonicalization.

* **Most of the raw molecular near-singular mass is trivial**, dominated by collinear molecules with an exact stabiliser rather than near-degenerate polyatomic ones.

* **Canonicalization did not improve retrieval accuracy.** The hard selector carries a small but seed-consistent cost relative to no treatment (-0.0152 +/- 0.0053 Recall@1 across three seeds, the same sign on each); its value is invariance, not accuracy.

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

* *Supporting run:* `waymo-retrieval-20260822-143602`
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

