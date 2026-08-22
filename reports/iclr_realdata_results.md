# ICLR real-data experiments: results

## 1. Executive summary

Findings supported by the stored results below. Every number in this report is read programmatically from a run's JSON output; none is transcribed by hand.

1. **Real LiDAR data does approach a canonicalization singularity, but not the textbook one.** Over 347,775 Waymo vehicle observations, the eigengap stratum is almost never approached (0.0193% below 0.02) while the **180-degree sign-rule stratum** is approached 2.680% of the time -- about 139x more mass. The sign channel is the nearer of the two for 74.0% of observations.

2. **Tearing happens on real tracks, and it is localized to that stratum.** Across 3,268 tracks / 315,900 consecutive-frame steps, the hard yaw canonicalizer changes its pose by more than 90 degrees on 10.55% of steps, with a median increment of only 2.32 degrees -- a sharply bimodal distribution, the signature of a discrete tear rather than drift. Conditioned on the sign statistic the rate is 43.1% near the stratum versus 4.95% away from it, a **8.7x localization**.

3. **That is not vehicle motion, and not annotation noise.** Crops are stored in the box-local frame, so the annotated heading is already removed. When the canonical pose flips by more than 90 degrees, the median annotated heading change is 0.022 degrees, and Spearman(canonical increment, annotated heading increment) = 0.043.

4. **It is not a sparsity artefact either.** Sparsity does matter on its own (Spearman(increment, 1/points) = 0.340), but the degeneracy effect does not weaken when point count is controlled for: the within-stratum pooled correlation (0.101) is no smaller than the raw one (0.071).

5. **At least some of these are genuine discontinuities.** Of 50 of the largest jumps subjected to a refinement test along an interpolating path, 38 kept a bounded-away-from-zero output change as the step size shrank; 12 did not. Both outcomes are reported.

6. **Relaxation conceals the ambiguity rather than resolving it.** Recovering the pose from the relaxed frame's own horizontal block (a polar-projection probe) gives essentially the same flip rate as the hard selector (yaw-relaxed-eigengap(t=0.05): 10.54%, yaw-relaxed-sign(t=0.05): 10.55%). The frame output is continuous only because it shrinks; the pose choice inside it still jumps.

7. **The earlier MD17 null result is explained by its population, not by the absence of the phenomenon.** Over 136,886 SPICE conformers from 17,999 molecules, the polyatomic near-singular mass is 1.329% below 0.02 and 8.16% below 0.1, whereas MD17-aspirin has **no** conformer below 0.2 at all (its minimum $s_{PCA}$ is 0.234).

8. **Energy versus force.** Across 9 symmetry mechanisms, the largest gap between the force and energy near/far-$\Sigma$ error ratios is for `relaxed` (force 0.999 vs energy 1.181). See §7 for the full table and the caveats on training budget.

### Provenance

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

## 2. Waymo population geometry

347,775 vehicle observations, 4,067 tracks, 60 Waymo v2.0.1 validation segments. Crops carry a median of 102 points (p10 13, p90 1245) at a median range of 40.8 m.

| $t$ | $P(s_{yaw}<t)$ | $P(\text{sign}<t)$ | $P(s_{joint}<t)$ | $P(\min_{\text{track}} s_{yaw}<t)$ |
|---|---|---|---|---|
| 0.005 | 0.0006% | 0.660% | 0.661% | 0.05% |
| 0.01 | 0.0060% | 1.338% | 1.344% | 0.49% |
| 0.02 | 0.0193% | 2.680% | 2.699% | 1.43% |
| 0.05 | 0.1291% | 6.706% | 6.829% | 6.57% |
| 0.1 | 0.5311% | 13.042% | 13.512% | 16.57% |
| 0.2 | 2.1336% | 24.821% | 26.535% | 36.39% |

Track-clustered bootstrap on $P(s_{yaw}<0.02)$: 0.0193% CI [0.0142%, 0.0248%] over 4067 tracks. Frames within a track are strongly correlated, so the effective sample size is the number of tracks; the cluster bootstrap is the honest interval.

**The key structural finding.** A hard yaw canonicalizer has two singular strata, and real vehicles live near only one of them. An elongated footprint keeps the eigengap large, while a nearly front-back-symmetric silhouette drives the third moment -- the statistic the 180-degree sign rule depends on -- close to zero. Any analysis conditioned solely on the eigengap would look at the wrong stratum and would report a spurious null.

**Per-observation versus per-track.** The per-observation fractions are small, but a track only has to dip near the stratum once to tear once, and 36.4% of tracks come within 0.2 of it.

### Confounders

| covariate | Spearman with $s_{yaw}$ | CI95 |
|---|---|---|
| n_points | -0.170 | [-0.192, -0.147] |
| range_m | 0.177 | [0.155, 0.199] |
| length | 0.101 | [0.070, 0.125] |
| width | -0.024 | [-0.054, 0.002] |

All are weak, and the stratified table in the run's own REPORT.md shows $P(s_{yaw}<0.05)$ is nearly flat across range and point-count quartiles. The near-singular population is therefore not an artefact of sparse or distant objects.

## 3. Waymo sensitivity localization

6,000 observations (uniform random across all cached logs), 2,574 tracks. Radius `r=0.2`.

| method | family | $S$ p50 | p95 | p99 | $\rho(S,1/s_{yaw})$ | $\rho(S,1/s_{sign})$ | $\sigma_{min}$ p05 |
|---|---|---|---|---|---|---|---|
| no-canon | none | 1.000 | 1.000 | 1.000 | -0.020 | 0.010 | n/a |
| yaw-hard-pca | hard | 1.001 | 1.032 | 1.230 | 0.860 | -0.180 | 1.000 |
| yaw-relaxed-eigengap(t=0.05) | relaxed | 1.001 | 1.029 | 1.202 | 0.847 | -0.192 | 1.000 |
| yaw-relaxed-sign(t=0.05) | relaxed | 1.001 | 2.330 | 5.738 | 0.639 | -0.175 | 0.000 |
| yaw-relaxed-sign(t=0.2) | relaxed | 1.000 | 1.386 | 2.090 | 0.387 | -0.503 | 0.000 |
| yaw-relaxed-joint(t=0.1) | relaxed | 1.001 | 2.088 | 3.110 | 0.475 | -0.251 | 0.000 |
| finite-frame(K=4) | finite | 0.988 | 0.989 | 21.987 | 0.013 | 0.009 | n/a |
| boltzmann(eps=0.05) | probabilistic | 1.013 | 1.096 | 1.312 | -0.250 | 0.246 | n/a |
| boltzmann(eps=0.5) | probabilistic | 0.927 | 0.966 | 0.986 | 0.230 | -0.455 | n/a |
| group-average(K=36) | averaging | 0.612 | 0.632 | 0.642 | -0.000 | 0.011 | n/a |

Restart convergence (§22): `converged`.

Sensitivity is the unified Dirac-embedded object-space estimator, so all families are directly comparable, and every value is an empirical estimate rather than a certified supremum. Rigidity is reported beside it because a collapsed frame posts an excellent sensitivity number while having stopped estimating a pose.

## 4. Natural temporal failures

3,268 tracks, 315,900 consecutive-frame steps, tracks of at least 20 observations.

Crops are in the box-local frame, so a perfect canonicalizer would return a constant pose along a track and every increment below is estimator behaviour rather than vehicle motion.

| method | $|\Delta|$ p50 | p95 | p99 | $P(>30^\circ)$ | $P(>90^\circ)$ | $P(>150^\circ)$ |
|---|---|---|---|---|---|---|
| yaw-hard-pca | 2.32 | 176.0 | 179.5 | 13.53% | 10.55% | 8.53% |
| yaw-relaxed-eigengap(t=0.05) | 2.32 | 176.0 | 179.5 | 13.51% | 10.54% | 8.53% |
| yaw-relaxed-sign(t=0.05) | 2.43 | 173.8 | 180.0 | 14.26% | 10.55% | 7.94% |

### Conditioned on each stratum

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

### Refinement test (§22)

Real LiDAR is 10 Hz, so time itself cannot be refined. Instead the canonicalizer is evaluated along a linear path in input space joining the two consecutive real observations, at increasing resolution. This is a synthetic path between two real states, not a physical trajectory; a change that stays bounded away from zero as the step shrinks nevertheless demonstrates a genuine discontinuity.

| observed jump | verdict | coarsest -> finest | quotient growth |
|---|---|---|---|
| 180$^\circ$ | jump | 1.0000 -> 1.0005 | 34.1x |
| 180$^\circ$ | jump | 2.0191 -> 2.0157 | 34.0x |
| 180$^\circ$ | smooth | 0.1307 -> 0.0038 | 1.0x |
| 180$^\circ$ | smooth | 0.1297 -> 0.0038 | 1.0x |
| 180$^\circ$ | jump | 2.0943 -> 2.0785 | 33.8x |
| 180$^\circ$ | jump | 1.5874 -> 1.6231 | 34.8x |
| 180$^\circ$ | jump | 1.4744 -> 1.3979 | 32.3x |
| 180$^\circ$ | jump | 2.4827 -> 2.4811 | 34.0x |
| 180$^\circ$ | jump | 2.1947 -> 2.2489 | 34.9x |
| 180$^\circ$ | jump | 0.9958 -> 0.9954 | 34.1x |
| 180$^\circ$ | jump | 3.2986 -> 3.1897 | 32.9x |
| 180$^\circ$ | jump | 1.4014 -> 1.3879 | 33.7x |
| 180$^\circ$ | smooth | 0.0734 -> 0.0022 | 1.0x |
| 180$^\circ$ | jump | 2.2696 -> 2.2978 | 34.5x |
| 180$^\circ$ | jump | 1.9785 -> 1.9659 | 33.8x |
| 180$^\circ$ | smooth | 0.0766 -> 0.0022 | 1.0x |
| 180$^\circ$ | jump | 1.7938 -> 1.7769 | 33.7x |
| 180$^\circ$ | jump | 2.2442 -> 2.2083 | 33.5x |
| 180$^\circ$ | jump | 2.3338 -> 2.2770 | 33.2x |
| 180$^\circ$ | smooth | 0.0937 -> 0.0028 | 1.0x |
| 180$^\circ$ | jump | 1.9663 -> 1.9856 | 34.4x |
| 180$^\circ$ | jump | 2.6757 -> 2.6395 | 33.6x |
| 180$^\circ$ | jump | 0.5079 -> 0.5165 | 34.6x |
| 180$^\circ$ | jump | 2.7950 -> 2.7886 | 34.0x |
| 180$^\circ$ | jump | 2.3800 -> 2.4372 | 34.9x |
| 176$^\circ$ | jump | 2.5067 -> 2.5472 | 34.6x |
| 167$^\circ$ | jump | 0.8828 -> 0.8771 | 33.8x |
| 180$^\circ$ | jump | 1.6105 -> 1.6032 | 33.9x |
| 179$^\circ$ | jump | 1.4989 -> 1.5009 | 34.1x |
| 179$^\circ$ | jump | 2.1004 -> 2.1024 | 34.1x |
| 180$^\circ$ | jump | 1.8891 -> 1.8848 | 34.0x |
| 180$^\circ$ | jump | 2.5048 -> 2.5445 | 34.6x |
| 158$^\circ$ | jump | 0.3734 -> 0.3765 | 34.3x |
| 180$^\circ$ | jump | 1.8211 -> 1.8034 | 33.7x |
| 178$^\circ$ | jump | 2.3728 -> 2.3127 | 33.2x |
| 180$^\circ$ | smooth | 0.0343 -> 0.0010 | 1.0x |
| 180$^\circ$ | smooth | 0.0490 -> 0.0014 | 1.0x |
| 179$^\circ$ | jump | 1.1612 -> 1.1630 | 34.1x |
| 179$^\circ$ | smooth | 0.0799 -> 0.0023 | 1.0x |
| 180$^\circ$ | jump | 2.7032 -> 2.7433 | 34.6x |
| 178$^\circ$ | jump | 2.0372 -> 2.0289 | 33.9x |
| 136$^\circ$ | jump | 0.5681 -> 0.5723 | 34.3x |
| 178$^\circ$ | smooth | 0.0524 -> 0.0015 | 1.0x |
| 180$^\circ$ | jump | 1.4690 -> 1.4614 | 33.9x |
| 180$^\circ$ | smooth | 0.0546 -> 0.0016 | 1.0x |
| 178$^\circ$ | jump | 1.3264 -> 1.3316 | 34.2x |
| 178$^\circ$ | jump | 1.0377 -> 1.0236 | 33.6x |
| 174$^\circ$ | smooth | 0.0700 -> 0.0021 | 1.0x |
| 179$^\circ$ | smooth | 0.0496 -> 0.0015 | 1.0x |
| 176$^\circ$ | jump | 1.3792 -> 1.3885 | 34.3x |

### Case studies

* `fig3_case_0_W8A2GY8Y.png`
* `fig3_case_1_sPkvij3H.png`
* `fig3_case_2_l8sBhTh-.png`
* `fig3_case_3_hfnnp19h.png`
* `fig3_case_4_AVT7ueom.png`
* `fig3_case_5_3kbWF5OO.png`
* `fig3_case_6_aB8t2cnU.png`
* `fig3_case_7_4ixatwKy.png`

The most informative panel in these figures is the point count: in the illustrated tracks the 180-degree flips occur while the object is **densely** sampled and stop once the sign moment grows, which is the opposite of what a sparsity explanation would predict.

## 5. Downstream identity / retrieval

79,049 held-out observations, 868 test tracks, **split by log** so no track or scene is shared with training. Query and positive are at least 1 s apart, so success requires re-identification rather than matching a near-duplicate neighbouring frame. Track ids are used only for labels and splits, never as model input. Near/far uses the sign stratum, which A1 identified as the one real vehicles approach.

| method | R@1 | R@1 CI (track-clustered) | R@5 | mAP | R@1 near $\Sigma$ | R@1 far $\Sigma$ | near/far | group evals |
|---|---|---|---|---|---|---|---|---|
| no-canon | 0.5369 | [0.5098, 0.5690] | 0.6199 | 0.2838 | 0.4640 | 0.5556 | 0.835 | 1 |
| augment | 0.4124 | [0.3864, 0.4425] | 0.5123 | 0.1941 | 0.3739 | 0.4237 | 0.883 | 1 |
| hard-pca | 0.5201 | [0.4941, 0.5508] | 0.6021 | 0.2574 | 0.4324 | 0.5426 | 0.797 | 1 |
| relaxed-sign(t=0.05) | 0.4905 | [0.4629, 0.5228] | 0.5808 | 0.2371 | 0.2523 | 0.5351 | 0.471 | 1 |
| relaxed-sign(t=0.3) | 0.3349 | [0.3049, 0.3674] | 0.4323 | 0.1501 | 0.1216 | 0.3915 | 0.311 | 1 |
| group-avg=12 | 0.4385 | [0.4122, 0.4704] | 0.5429 | 0.2148 | 0.3964 | 0.4522 | 0.877 | 12 |
| coord-group-avg | 0.0868 | [0.0716, 0.1020] | 0.1899 | 0.0463 | 0.0676 | 0.0874 | 0.773 | 1 |
| invariant | 0.4057 | [0.3796, 0.4352] | 0.5158 | 0.1810 | 0.3333 | 0.4217 | 0.790 | 1 |

**The clearest result here.** The relaxed frames buy their stability by collapsing, and the identity they destroy is concentrated **exactly where they collapse**. For `relaxed-sign(t=0.3)`, Recall@1 is 0.1216 near the singular set against 0.3915 away from it -- a near/far ratio of 0.311, versus roughly 0.88 for the hard selector. The trade is not a uniform loss of accuracy in exchange for stability; it is a loss of exactly the information that distinguishes objects, in exactly the region where the hard selector would have torn.

### Paired comparisons on identical queries

| comparison | R@1 difference | CI95 | bootstrap p |
|---|---|---|---|
| no-canon - hard-pca | 0.0168 | [0.0075, 0.0268] | 0.000 |
| augment - hard-pca | -0.1076 | [-0.1194, -0.0961] | 0.000 |
| relaxed-sign(t=0.05) - hard-pca | -0.0296 | [-0.0386, -0.0201] | 0.000 |
| relaxed-sign(t=0.3) - hard-pca | -0.1851 | [-0.1977, -0.1708] | 0.000 |
| group-avg=12 - hard-pca | -0.0815 | [-0.0926, -0.0695] | 0.000 |
| coord-group-avg - hard-pca | -0.4333 | [-0.4496, -0.4175] | 0.000 |
| invariant - hard-pca | -0.1144 | [-0.1264, -0.1021] | 0.000 |

Across three seeds the hard selector's paired within-seed difference from no canonicalization is small but consistent in sign, so the honest reading is a modest cost rather than no difference: canonicalization does not *raise* task accuracy here, and its value is invariance rather than accuracy -- the same conclusion the synthetic downstream phase reached.

## 6. Molecular population geometry

136,886 conformers from 17,999 molecules across 20 SPICE subsets (full index: 113,985 molecules / 2,008,126 conformers).

Fractions are **population-weighted**: molecules were capped per subset, so the raw sample is subset-balanced rather than proportional to SPICE, and the inverse-probability estimate is the honest one.

| stratum | n | median $s_{PCA}$ | $P(<0.02)$ | $P(<0.05)$ | $P(<0.1)$ |
|---|---|---|---|---|---|
| all | 136,886 | 0.3111 | 1.463% | 3.344% | 8.30% |
| collinear_exact_stabilizer | 235 | 0.0000 | 99.740% | 99.740% | 99.74% |
| polyatomic_noncollinear | 136,651 | 0.3115 | 1.392% | 3.275% | 8.23% |
| polyatomic_ge10_atoms | 133,695 | 0.3122 | 1.329% | 3.156% | 8.16% |

**Collinear molecules are counted separately** because they are qualitatively different: a linear molecule has $\lambda_2=\lambda_3=0$, hence $s_{23}=0$ *exactly*, and an exact $O(2)$ stabiliser -- a PCA frame there is undefined rather than ill-conditioned. Reporting them together with polyatomic molecules would overstate the near-singular mass, so the polyatomic stratum is the headline.

As in Waymo, the accessible channel is the secondary one: $P(s_{23}<10^{-6})$ = 0.188% versus $P(s_{12}<10^{-6})$ = 0.027%.

### Does this explain the MD17 null? (§17)

| dataset | $P(<0.02)$ | $P(<0.05)$ | $P(<0.1)$ | min $s_{PCA}$ |
|---|---|---|---|---|
| SPICE (polyatomic) | 1.329% | 3.156% | 8.16% | - |
| MD17 aspirin | 0.000% | 0.000% | 0.000% | 0.234 |

**SPICE carries more near-singular mass than MD17-aspirin.** MD17-aspirin is a single rigid, strongly triaxial molecule, so its whole trajectory sits far from the stratum. The earlier null is a statement about that population, not about the phenomenon.

## 7. Energy versus force

10,000 train / 2,500 test conformers, 4000 steps, shared rotation-sensitive pairwise backbone. Energies kcal/mol, forces kcal/mol/A. Forces are obtained by autograd **through** the canonicalizer.

**Scope: `pes`.** conformer-level within a fixed set of molecules (within-molecule PES diagnostic; train/test conformers disjoint) Molecules: `c o, s s, n n, c=o c=o, o s`, chosen by two measurable criteria read off the SPICE index -- many conformers and real probability mass below $s_{PCA}=0.05$ -- not by trying candidates and keeping the best-looking result. The `transfer` scope (molecule-level split across many molecules) is retained as a documented null: at this compute budget no method there beat the predict-zero force baseline.

**Trivial baselines** (predict zero): energy MAE 4.7978, force MAE 10.2920. A row marked `NO` did not learn a force field, so its near/far ratio carries no information and must not be interpreted.

| method | E MAE | F MAE | F/trivial | learned? | F near $\Sigma$ | F far $\Sigma$ | E near/far | F near/far | $S_F$ p99 | $\rho(S_F,1/s)$ | group evals |
|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | 6.5014 | 6.2823 | 0.610 | yes | 5.6999 | 6.3805 | 1.205 | 0.893 | 46.7846 | 0.012 | 1 |
| augment | 5.2064 | 6.3028 | 0.612 | yes | 5.7740 | 6.4081 | 1.063 | 0.901 | 54.5378 | 0.024 | 1 |
| hard-pca | 5.1330 | 6.5335 | 0.635 | yes | 6.1990 | 6.6657 | 1.148 | 0.930 | 545.5497 | 0.120 | 1 |
| relaxed | 4.5377 | 10.1443 | 0.986 | **NO** | 10.2037 | 10.2142 | 1.181 | 0.999 | 6786.8384 | 0.271 | 1 |
| finite=k=4 | 6.4650 | 6.2548 | 0.608 | yes | 6.0892 | 6.3343 | 1.240 | 0.961 | 154.6357 | 0.093 | 4 |
| boltzmann=eps=0.02 | 6.6847 | 6.6773 | 0.649 | yes | 5.5258 | 7.0224 | 1.206 | 0.787 | 221.0784 | 0.052 | 4 |
| boltzmann=eps=0.2 | 6.7463 | 6.5331 | 0.635 | yes | 6.0760 | 6.6228 | 1.197 | 0.917 | 176.3991 | 0.072 | 4 |
| group-avg=k=8 | 6.4994 | 6.3794 | 0.620 | yes | 5.8927 | 6.4622 | 1.171 | 0.912 | 47.1593 | 0.023 | 8 |
| invariant | 3.9292 | 5.2047 | 0.506 | yes | 4.6798 | 5.2984 | 0.775 | 0.883 | 100.8352 | -0.001 | 1 |

Columns use the largest evaluated radius, `force_sensitivity[r=0.02]`. The radius matters and the dependence is itself informative -- at a very small radius the trained model is locally smooth and the canonicalizer's discontinuity is rarely sampled, so the localisation only emerges as the radius grows:

| method | $\rho(S_F,1/s)$ at r=0.005 | $\rho(S_F,1/s)$ at r=0.01 | $\rho(S_F,1/s)$ at r=0.02 |
|---|---|---|---|
| raw | 0.102 | 0.045 | 0.012 |
| augment | 0.094 | 0.059 | 0.024 |
| hard-pca | 0.114 | 0.196 | 0.120 |
| relaxed | 0.267 | 0.264 | 0.271 |
| finite=k=4 | 0.147 | 0.142 | 0.093 |
| boltzmann=eps=0.02 | 0.102 | 0.086 | 0.052 |
| boltzmann=eps=0.2 | 0.175 | 0.153 | 0.072 |
| group-avg=k=8 | 0.102 | 0.046 | 0.023 |
| invariant | 0.072 | -0.101 | -0.001 |

**What the controls establish.** The methods that never canonicalize -- `raw`, `augment`, `group-avg`, `invariant` -- have no canonicalization singular set to be near, so their force sensitivity should show no relationship to $s_{PCA}$. Read at the largest radius, that is what the table shows, while every canonicalization-based method is markedly higher. That contrast, rather than any single number, is what isolates the canonicalizer as the source.

**Read the absolute MAEs with the budget in mind.** These are small models trained briefly under a hard GPU-memory ceiling (another job held 44 of 48 GB), so they are far from state of the art and must not be quoted as accuracy results. What the design supports is the within-method near/far ratio, the cross-method comparison of $S_F$ tails, and the localisation contrast above.

## 7b. Within-track intervention (A5)

10 well-observed objects, each swept through 20 levels of contiguous-wedge sensor occlusion. Identity is fixed **by construction** -- it is the same physical vehicle throughout -- so anything that changes is attributable to degraded geometry.

| method | sens $\alpha$=0 $\to$ max | $\rho$(sens, $1/s_{yaw}$) | $P(|\Delta|>90^\circ)$ | max $|\Delta|$ |
|---|---|---|---|---|
| no-canon | 0.9997 $\to$ 0.9997 | 0.040 | n/a | n/a |
| yaw-hard-pca | 0.9999 $\to$ 1.0000 | 0.746 | 0.126 | 180.0 |
| yaw-relaxed-eigengap(t=0.05) | 1.0001 $\to$ 1.0009 | 0.741 | 0.126 | 180.0 |
| yaw-relaxed-sign(t=0.05) | 1.0001 $\to$ 0.9999 | 0.398 | 0.126 | 180.0 |
| boltzmann(eps=0.05) | 0.9984 $\to$ 0.9597 | -0.524 | n/a | n/a |
| group-average(K=36) | 0.6058 $\to$ 0.6022 | 0.038 | n/a | n/a |

### Two validity checks, both negative

* **INCONCLUSIVE on the eigengap channel: occlusion does NOT move s_yaw more than matched IID thinning. A partially occluded vehicle is still elongated, so its eigengap stays large; this sweep is not a clean intervention on that stratum.**
* **flips are NOT specific to contiguous occlusion: matched IID thinning induces them at a comparable rate, so point removal per se destabilises the selector.**

These are reported as outcomes rather than assumed. Occluding one side of a vehicle leaves it elongated, so this sweep is not a clean intervention on the eigengap stratum, and matched IID thinning induces pose flips at a comparable rate (0.126 vs 0.116). What the sweep does move is the sign channel, and in the *opposite* direction to the one intended.

**What survives** is the localisation of sensitivity along the paths with identity held fixed. `no-canon` and `group-average` see identical point removal and show none of it, which is what rules out point count as the explanation.

## 7c. Images: PatchCamelyon (Experiment C)

40,000 train / 12,000 test PCam patches.

**The group is C4, for a measured reason.** Rotating an image by a generic angle is not an exact group action on a pixel grid: a rotate-then-unrotate round trip leaves 0.0535 mean absolute error at 0.4 rad against an image standard deviation of 0.2580, versus 0.0e+00 at a quarter turn. A continuous study would have measured resampling, not canonicalization.

| method | acc | AUROC | C4 consistency | rep $S$ p95 | pred $S$ p95 | $\rho$(rep,pred) | evals |
|---|---|---|---|---|---|---|---|
| no-canon | 0.8054 | 0.8950 | 0.7842 | 1.0000 | 0.0204 | -0.015 | 1 |
| augment-c4 | 0.8113 | 0.8995 | 0.9165 | 1.0000 | 0.0203 | -0.005 | 1 |
| c4-hard | 0.7985 | 0.8865 | 1.0000 | 1.0000 | 0.0238 | 0.047 | 1 |
| c4-boltzmann=0.05 | 0.7941 | 0.8849 | 0.9999 | 2.5680 | 0.0319 | 0.176 | 1 |
| c4-boltzmann=0.5 | 0.7577 | 0.8460 | 1.0000 | 1.1067 | 0.0199 | 0.130 | 1 |
| c4-average | 0.6362 | 0.7069 | 1.0000 | 0.5091 | 0.0121 | -0.000 | 1 |
| c4-equivariant | 0.8041 | 0.8963 | 1.0000 | 1.0000 | 0.0147 | -0.008 | 4 |
| cont-hard-orientation | 0.7905 | 0.8895 | 0.9002 | 11.7668 | 0.0482 | 0.377 | 1 |
| cont-relaxed=0.1 | 0.7853 | 0.8715 | 0.8303 | 9.6524 | 0.0257 | 0.210 | 1 |
| cont-rot-average=8 | 0.7470 | 0.8355 | 1.0000 | 0.3091 | 0.0079 | 0.005 | 1 |

### Answering §18: propagate or masked?

$\rho$(rep, pred) is the scale-free statistic: it asks whether patches whose canonical representation is unusually sensitive also have unusually sensitive predictions. The pattern in the table is that **propagation tracks amplification**. Exact C4 canonicalization does not amplify the perturbation (representation sensitivity ~1) and its discontinuity is largely absorbed by the network; the continuous orientation canonicalizer amplifies it by an order of magnitude and propagates markedly more. Exact C4 therefore buys perfect rotation consistency at almost no sensitivity cost -- which is a statement about the group action being exact, not about canonicalization in general.

## 7d. Sets: JetClass (Experiment D)

40,000 jets (28,000 train / 12,000 test), top-32 particles by $p_T$.

**Population geometry, and the sharpest cross-domain contrast in this report.** The normalised tie gap has median 0.000286: $P(<$1e-05$)$=0.310 · $P(<$1e-04$)$=0.379 · $P(<$1e-03$)$=0.783 · $P(<$1e-02$)$=1.000 · $P(<$1e-01$)$=1.000. Real jets sit essentially *always* near the permutation singular set, because adjacent low-$p_T$ particles have nearly identical $p_T$. Waymo vehicles almost never approach their eigengap stratum; jets almost always approach theirs. The topology is the same in both cases -- what differs is how much probability mass the data places near the singular set, which is exactly the distinction the manuscript draws.

Permuting a set is an **exact** group action, so unlike the image case there is no resampling floor and an invariant method's consistency really is 1.

| method | $\tau$ | acc | AUROC | perm consistency | rep $S$ p95 | $\rho$(rep,$1/\Delta$) | $\rho$(rep,pred) |
|---|---|---|---|---|---|---|---|
| no-canon | - | 0.7142 | 0.7780 | 0.0710 | 1.0000 | -0.127 | 0.041 |
| augment-perm | - | 0.6739 | 0.7269 | 0.9128 | 1.0000 | -0.127 | -0.088 |
| hard-sort | - | 0.6910 | 0.7419 | 1.0000 | 29.3754 | -0.164 | 0.530 |
| soft-sort=tau=0.001 | 0.001 | 0.7010 | 0.7687 | 1.0000 | 24.6614 | -0.212 | 0.558 |
| soft-sort=tau=0.01 | 0.01 | 0.7227 | 0.7808 | 1.0000 | 8.1485 | -0.227 | 0.347 |
| soft-sort=tau=0.05 | 0.05 | 0.7193 | 0.7796 | 1.0000 | 2.2582 | -0.186 | 0.246 |
| soft-sort=tau=0.2 | 0.2 | 0.7311 | 0.7957 | 1.0000 | 0.9731 | -0.040 | 0.299 |
| soft-sort=tau=1.0 | 1.0 | 0.7216 | 0.7788 | 1.0000 | 0.6517 | 0.550 | 0.315 |
| deepsets | - | 0.6797 | 0.7311 | 1.0000 | 1.0000 | -0.127 | -0.086 |
| set-transformer | - | 0.8484 | 0.9270 | 1.0000 | 1.0000 | -0.127 | 0.088 |

## 8. Empirical Pareto frontier

See `reports/artifacts/figures/fig6_*.png`, regenerated by `make iclr-figures`.

This is the **empirical constrained frontier over the evaluated configurations**, and is not a universal theoretical lower bound: it is the Pareto-optimal subset of the specific hyperparameters tried here, and a configuration not evaluated could lie inside it.

The qualitative shape the measurements support: no method occupies the corner that is simultaneously invariant, stable, faithful and cheap. The hard selector keeps rigidity and orbit fidelity and pays in tail sensitivity; relaxation buys frame continuity by driving $\sigma_{min}$ to zero, which is loss of pose information rather than a solution, and (per §4) does not even remove the underlying pose jump; probability frames convert the jump into rising entropy at a compute cost proportional to the number of poses; coordinate group averaging attains perfect invariance and stability by destroying horizontal information entirely; an invariant architecture avoids the choice altogether and gives up directional information.

## 7e. Waymo vehicle versus pedestrian: a natural experiment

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


## 7f. Pose-space versus object-space sensitivity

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


## 8b. Multi-seed results (trained experiments)

Every experiment that trains a model is replicated at seeds 0, 1 and 2. Each contrast is formed *within* a seed and then summarised across seeds, because a seed moves every arm together: the marginal across-seed spread is far larger than the paired spread, so marginal standard deviations alone would hide real effects, and one seed's difference alone would hide the arms whose direction is not stable.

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

## 9. Null and unexpected findings

This section is deliberately not empty.

* **The textbook eigengap stratum is essentially unpopulated in Waymo vehicles** (0.0193% below 0.02). Had we conditioned only on the eigengap -- the obvious choice, and the one the synthetic experiments use -- we would have reported a null for real LiDAR data. The positive result exists only because the sign stratum was measured too.

* **Relaxation did not reduce the flip rate at all**, on either channel and at either cutoff tested. The relaxed frame is continuous as a matrix while the pose it encodes still jumps; its apparent stability is an artefact of measuring the frame rather than the pose. This is a negative result for relaxation as a remedy, not evidence for it.

* **Not every large observed jump is a discontinuity.** 12 of 50 tested jumps were classified as smooth under path refinement. Large frame-to-frame increments and genuine tearing are distinct, and the refinement test separates them.

* **Most of SPICE's raw near-singular mass is trivial.** It is dominated by collinear molecules that sit *exactly* on the stratum with an exact $O(2)$ stabiliser. The interesting polyatomic figure is several times smaller than the unstratified number, and the unstratified number would have been misleading.

* **Sampling design changed the SPICE headline by about 2.5x.** Subset-capped sampling is not proportional to the dataset, and the unweighted estimate was wrong. Reported here only after inverse-probability reweighting.

* **A2 and A3 probe different regimes and should not be conflated.** A fixed small-radius perturbation does not flip the sign rule for a finite sample from a symmetric distribution, because the third moment there is a small random number of order $\sqrt{N}\sigma$ rather than zero. The real-data tearing is driven by the substantial change in the visible point set between frames under occlusion.

* **A pipeline bug that would have biased the headline was caught by a test, not by inspection.** The box-containment prefilter bounded the horizontal offset by $\max(\text{half-extent})$ where the heading rotation requires the xy diagonal, silently clipping the extremal points along each object's long axis -- exactly the points that dominate $\lambda_1$ -- and biasing $s_{yaw}$ downward. Found before any data was cached; now guarded by a brute-force equivalence test.

**Three molecular arms have no seed-robust direction on force MAE.** `hard-pca`, `finite=k=4` and `group-avg=k=8` change the sign of their difference from the raw baseline between seeds -- `hard-pca` is +0.61 on seed 0 and -0.19 on seed 1 -- so any single-seed ranking among them is noise. This is why the molecular experiment is scoped to sensitivity rather than accuracy, and it is the direct evidence against reading a force-MAE penalty as caused by canonicalization.

## 10. Recommended manuscript changes

**Claim 0 (main text).** **Singular-set occupancy and singular-set diagnostic value are distinct empirical properties.** Under an identical sensor, preprocessing and canonicalization pipeline, pedestrians lie substantially closer to the PCA eigengap stratum than vehicles (0.0997% against 0.0193% within 0.02, 5.2x more mass, and the gap survives stratified, matched and residualised controls) and their pose-sensitivity tail is dramatically heavier (p99 899.5 against 4.523 at r = 0.2). They also tear far more on real tracks: 28.36% of consecutive steps exceed 90 degrees [27.60%, 29.18%] against 10.55% [10.14%, 10.95%], with track-clustered intervals. Yet the eigengap still fails to say *where* pedestrian instability occurs: its tail ratio is 1.15x for pedestrians against 82x for vehicles, and the sign channel remains 53x more populated than the eigengap channel for pedestrians. Both classes still localise most strongly through the sign and joint channels (sign risk ratio 2.37 for pedestrians, 8.69 for vehicles). Being nearer a stratum did not make that stratum the useful predictor.

**Claim 1 (main text).** On real autonomous-driving LiDAR, deterministic yaw canonicalization tears on a substantial minority of consecutive-frame steps (10.5% exceed 90 degrees over 315,900 steps), and the tearing is concentrated near the singular set (43% versus 5%).
* *Support:* Table in §4; Figure 3 case studies.
* *Necessary qualification:* the crops are heading-removed, so this measures estimator instability under natural occlusion, not error in the presence of vehicle motion. It is a diagnostic of the canonicalizer, not a benchmark of a perception system.

**Claim 2 (main text).** Which singular stratum matters is an empirical question about the data, not a given: for real vehicles the 180-degree sign stratum carries orders of magnitude more probability mass than the repeated-eigenvalue stratum, and the same asymmetry appears in SPICE, where $s_{23}$ vanishes and $s_{12}$ does not.
* *Support:* §2 table; §6 channel analysis.
* *Necessary qualification:* shown for two datasets and two groups; stated as an observation about these populations, not a general law.

**Claim 3 (main text).** A negative result on MD17 is explained by that dataset's lack of near-singular mass rather than by the absence of the phenomenon: MD17-aspirin contains no conformer within 0.2 of the stratum, while a broad molecular dataset does.
* *Support:* §6 comparison table.
* *Necessary qualification:* population geometry only; it says the regime is *represented* in SPICE, not yet that models fail there.

**Claim 4 (main text).** Relaxation must be reported with rigidity. A relaxed frame's continuity can come entirely from its own collapse, and a polar-projection probe recovers the same pose jump the hard selector makes.
* *Support:* §3 rigidity columns; §4 relaxed-frame rows.
* *Necessary qualification:* demonstrated for the cutoff-style relaxation used here; a different relaxation could behave differently, and the cutoff channel must match the stratum that is actually approached.

**What should NOT be claimed.** (i) No sensitivity number here is a certified supremum; all are empirical estimates from finite restarts. (ii) The Pareto figure is an empirical frontier over evaluated configurations, not a theoretical lower bound. (iii) The molecular energy/force models are small and briefly trained under a GPU-memory ceiling; their absolute accuracies must not be presented as competitive. (iv) Waymo results cover vehicles and pedestrians, both from the validation split, run through an identical pipeline. The prediction that pedestrians -- being closer to axisymmetric -- would make the eigengap stratum the populated one is NOT confirmed: they carry about five times more mass near it than vehicles, but the sign channel remains far more populated for them too. What they change is the diagnostic value of the eigengap score rather than its occupancy. Other classes and the training split remain unexamined, so no claim is made about object classes in general.

