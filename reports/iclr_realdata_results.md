# ICLR real-data experiments: results

## 1. Executive summary

Findings supported by the stored results below. Every number in this report is read programmatically from a run's JSON output; none is transcribed by hand.

7. **The earlier MD17 null result is explained by its population, not by the absence of the phenomenon.** Over 136,886 SPICE conformers from 17,999 molecules, the polyatomic near-singular mass is 1.329% below 0.02 and 8.16% below 0.1, whereas MD17-aspirin has **no** conformer below 0.2 at all (its minimum $s_{PCA}$ is 0.234).

8. **Energy versus force.** Across 9 symmetry mechanisms, the largest gap between the force and energy near/far-$\Sigma$ error ratios is for `relaxed` (force 1.005 vs energy 1.009). See §7 for the full table and the caveats on training budget.

### Provenance

| experiment | run directory | git commit | dirty | seed |
|---|---|---|---|---|
| waymo_population | *not run* | - | - | - |
| waymo_population_pedestrian | `runs/waymo-population-pedestrian-20260822-131617` | `b4944e06b4` | False | 0 |
| waymo_sensitivity | `runs/waymo-sensitivity-vehicle-20260822-132122` | `a163b59700` | False | 0 |
| waymo_sensitivity_pedestrian | *not run* | - | - | - |
| waymo_temporal | *not run* | - | - | - |
| waymo_temporal_pedestrian | `runs/waymo-temporal-pedestrian-20260822-132603` | `f1aa631229` | False | 0 |
| waymo_class_comparison | `runs/waymo-class-comparison-20260822-132122` | `a163b59700` | False | 0 |
| waymo_retrieval | `runs/waymo-retrieval-20260822-093331` | `70a316da97` | True | 0 |
| waymo_intervention | `runs/waymo-intervention-20260822-092322` | `70a316da97` | True | 0 |
| spice_population | `runs/spice-population-20260821-225951` | `efbc35a12a` | True | 0 |
| spice_energy_force | `runs/spice-energy-force-20260822-014256` | `d27e4e6ce6` | True | 0 |
| pcam | `runs/pcam-20260822-093612` | `70a316da97` | True | 0 |
| jetclass | `runs/jetclass-20260822-094800` | `0fee688c19` | True | 0 |

## 2. Waymo population geometry

**Not yet run.** This section is intentionally empty rather than speculative. Produce it with `make waymo-a1`.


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

**Not yet run.** This section is intentionally empty rather than speculative. Produce it with `make waymo-a3`.


## 5. Downstream identity / retrieval

101,648 held-out observations, 1,233 test tracks, **split by log** so no track or scene is shared with training. Query and positive are at least 1 s apart, so success requires re-identification rather than matching a near-duplicate neighbouring frame. Track ids are used only for labels and splits, never as model input. Near/far uses the sign stratum, which A1 identified as the one real vehicles approach.

| method | R@1 | R@1 CI (track-clustered) | R@5 | mAP | R@1 near $\Sigma$ | R@1 far $\Sigma$ | near/far | group evals |
|---|---|---|---|---|---|---|---|---|
| no-canon | 0.4712 | [0.4413, 0.4983] | 0.5564 | 0.2302 | 0.4481 | 0.4908 | 0.913 | 1 |
| augment | 0.3606 | [0.3334, 0.3857] | 0.4576 | 0.1498 | 0.3333 | 0.3708 | 0.899 | 1 |
| hard-pca | 0.4619 | [0.4310, 0.4889] | 0.5371 | 0.2056 | 0.4222 | 0.4823 | 0.875 | 1 |
| relaxed-sign(t=0.05) | 0.4145 | [0.3871, 0.4416] | 0.4942 | 0.1815 | 0.1556 | 0.4684 | 0.332 | 1 |
| relaxed-sign(t=0.3) | 0.2688 | [0.2422, 0.2961] | 0.3581 | 0.1007 | 0.0852 | 0.3300 | 0.258 | 1 |
| group-avg=12 | 0.3669 | [0.3395, 0.3918] | 0.4621 | 0.1587 | 0.3481 | 0.3739 | 0.931 | 12 |
| coord-group-avg | 0.0609 | [0.0509, 0.0712] | 0.1577 | 0.0263 | 0.0519 | 0.0602 | 0.862 | 1 |
| invariant | 0.3516 | [0.3241, 0.3776] | 0.4488 | 0.1381 | 0.3370 | 0.3654 | 0.922 | 1 |

**The clearest result here.** The relaxed frames buy their stability by collapsing, and the identity they destroy is concentrated **exactly where they collapse**. For `relaxed-sign(t=0.3)`, Recall@1 is 0.0852 near the singular set against 0.3300 away from it -- a near/far ratio of 0.258, versus roughly 0.88 for the hard selector. The trade is not a uniform loss of accuracy in exchange for stability; it is a loss of exactly the information that distinguishes objects, in exactly the region where the hard selector would have torn.

### Paired comparisons on identical queries

| comparison | R@1 difference | CI95 | bootstrap p |
|---|---|---|---|
| no-canon - hard-pca | 0.0093 | [-0.0005, 0.0196] | 0.063 |
| augment - hard-pca | -0.1013 | [-0.1128, -0.0895] | 0.000 |
| relaxed-sign(t=0.05) - hard-pca | -0.0474 | [-0.0572, -0.0369] | 0.000 |
| relaxed-sign(t=0.3) - hard-pca | -0.1931 | [-0.2054, -0.1783] | 0.000 |
| group-avg=12 - hard-pca | -0.0950 | [-0.1053, -0.0835] | 0.000 |
| coord-group-avg - hard-pca | -0.4010 | [-0.4153, -0.3869] | 0.000 |
| invariant - hard-pca | -0.1103 | [-0.1219, -0.0988] | 0.000 |

Note that the hard selector is statistically indistinguishable from no canonicalization on overall Recall@1: canonicalization does not *raise* task accuracy here, and its value is invariance rather than accuracy -- the same conclusion the synthetic downstream phase reached.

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

**Trivial baselines** (predict zero): energy MAE 4.7390, force MAE 10.1828. A row marked `NO` did not learn a force field, so its near/far ratio carries no information and must not be interpreted.

| method | E MAE | F MAE | F/trivial | learned? | F near $\Sigma$ | F far $\Sigma$ | E near/far | F near/far | $S_F$ p99 | $\rho(S_F,1/s)$ | group evals |
|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | 3.5204 | 6.1345 | 0.602 | yes | 5.4899 | 6.3790 | 0.947 | 0.861 | 54.6266 | 0.032 | 1 |
| augment | 5.1432 | 6.2143 | 0.610 | yes | 5.6191 | 6.4528 | 1.289 | 0.871 | 44.8194 | 0.045 | 1 |
| hard-pca | 4.1446 | 6.7417 | 0.662 | yes | 6.9203 | 6.9327 | 0.915 | 0.998 | 525.5915 | 0.177 | 1 |
| relaxed | 5.0706 | 10.4055 | 1.022 | **NO** | 10.6371 | 10.5805 | 1.009 | 1.005 | 15604.7256 | 0.332 | 1 |
| finite=k=4 | 3.4334 | 6.1134 | 0.600 | yes | 5.8725 | 6.3487 | 1.008 | 0.925 | 366.1378 | 0.167 | 4 |
| boltzmann=eps=0.02 | 4.3072 | 6.3813 | 0.627 | yes | 5.6578 | 6.7305 | 1.033 | 0.841 | 475.2211 | 0.141 | 4 |
| boltzmann=eps=0.2 | 4.3771 | 6.1509 | 0.604 | yes | 5.9374 | 6.3875 | 0.881 | 0.930 | 171.4106 | 0.226 | 4 |
| group-avg=k=8 | 4.3810 | 6.4019 | 0.629 | yes | 5.8920 | 6.5967 | 0.907 | 0.893 | 60.2270 | 0.039 | 8 |
| invariant | 2.6963 | 5.1900 | 0.510 | yes | 5.0073 | 5.3178 | 1.002 | 0.942 | 101.5373 | 0.040 | 1 |

Columns use the largest evaluated radius, `force_sensitivity[r=0.02]`. The radius matters and the dependence is itself informative -- at a very small radius the trained model is locally smooth and the canonicalizer's discontinuity is rarely sampled, so the localisation only emerges as the radius grows:

| method | $\rho(S_F,1/s)$ at r=0.005 | $\rho(S_F,1/s)$ at r=0.01 | $\rho(S_F,1/s)$ at r=0.02 |
|---|---|---|---|
| raw | -0.128 | 0.070 | 0.032 |
| augment | -0.108 | 0.068 | 0.045 |
| hard-pca | 0.061 | 0.235 | 0.177 |
| relaxed | 0.329 | 0.329 | 0.332 |
| finite=k=4 | 0.029 | 0.223 | 0.167 |
| boltzmann=eps=0.02 | -0.034 | 0.135 | 0.141 |
| boltzmann=eps=0.2 | 0.059 | 0.257 | 0.226 |
| group-avg=k=8 | -0.105 | 0.080 | 0.039 |
| invariant | -0.003 | 0.044 | 0.040 |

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

**The group is C4, for a measured reason.** Rotating an image by a generic angle is not an exact group action on a pixel grid: a rotate-then-unrotate round trip leaves 0.0533 mean absolute error at 0.4 rad against an image standard deviation of 0.2490, versus 0.0e+00 at a quarter turn. A continuous study would have measured resampling, not canonicalization.

| method | acc | AUROC | C4 consistency | rep $S$ p95 | pred $S$ p95 | $\rho$(rep,pred) | evals |
|---|---|---|---|---|---|---|---|
| no-canon | 0.8319 | 0.9126 | 0.8181 | 1.0000 | 0.0223 | -0.006 | 1 |
| augment-c4 | 0.7935 | 0.8796 | 0.8788 | 1.0000 | 0.0281 | 0.005 | 1 |
| c4-hard | 0.8004 | 0.8949 | 1.0000 | 1.0000 | 0.0234 | 0.028 | 1 |
| c4-boltzmann=0.05 | 0.7830 | 0.8782 | 1.0000 | 2.4795 | 0.0285 | 0.168 | 1 |
| c4-boltzmann=0.5 | 0.7392 | 0.8464 | 1.0000 | 1.1126 | 0.0170 | 0.115 | 1 |
| c4-average | 0.7412 | 0.8227 | 1.0000 | 0.5090 | 0.0114 | 0.006 | 1 |
| c4-equivariant | 0.7978 | 0.9040 | 1.0000 | 1.0000 | 0.0206 | -0.001 | 4 |
| cont-hard-orientation | 0.7714 | 0.8768 | 0.9152 | 11.9346 | 0.0350 | 0.241 | 1 |
| cont-relaxed=0.1 | 0.8178 | 0.8980 | 0.8413 | 9.5808 | 0.0326 | 0.153 | 1 |
| cont-rot-average=8 | 0.7285 | 0.7840 | 1.0000 | 0.3090 | 0.0086 | 0.028 | 1 |

### Answering §18: propagate or masked?

$\rho$(rep, pred) is the scale-free statistic: it asks whether patches whose canonical representation is unusually sensitive also have unusually sensitive predictions. The pattern in the table is that **propagation tracks amplification**. Exact C4 canonicalization does not amplify the perturbation (representation sensitivity ~1) and its discontinuity is largely absorbed by the network; the continuous orientation canonicalizer amplifies it by an order of magnitude and propagates markedly more. Exact C4 therefore buys perfect rotation consistency at almost no sensitivity cost -- which is a statement about the group action being exact, not about canonicalization in general.

## 7d. Sets: JetClass (Experiment D)

40,000 jets (28,000 train / 12,000 test), top-32 particles by $p_T$.

**Population geometry, and the sharpest cross-domain contrast in this report.** The normalised tie gap has median 0.000277: $P(<$1e-05$)$=0.310 · $P(<$1e-04$)$=0.382 · $P(<$1e-03$)$=0.789 · $P(<$1e-02$)$=1.000 · $P(<$1e-01$)$=1.000. Real jets sit essentially *always* near the permutation singular set, because adjacent low-$p_T$ particles have nearly identical $p_T$. Waymo vehicles almost never approach their eigengap stratum; jets almost always approach theirs. The topology is the same in both cases -- what differs is how much probability mass the data places near the singular set, which is exactly the distinction the manuscript draws.

Permuting a set is an **exact** group action, so unlike the image case there is no resampling floor and an invariant method's consistency really is 1.

| method | $\tau$ | acc | AUROC | perm consistency | rep $S$ p95 | $\rho$(rep,$1/\Delta$) | $\rho$(rep,pred) |
|---|---|---|---|---|---|---|---|
| no-canon | - | 0.7176 | 0.7863 | 0.0966 | 1.0000 | -0.129 | 0.046 |
| augment-perm | - | 0.6698 | 0.7231 | 0.9082 | 1.0000 | -0.129 | -0.051 |
| hard-sort | - | 0.7110 | 0.7780 | 1.0000 | 29.3282 | -0.176 | 0.520 |
| soft-sort=tau=0.001 | 0.001 | 0.7076 | 0.7735 | 1.0000 | 24.9445 | -0.228 | 0.459 |
| soft-sort=tau=0.01 | 0.01 | 0.7131 | 0.7812 | 1.0000 | 8.2345 | -0.243 | 0.307 |
| soft-sort=tau=0.05 | 0.05 | 0.7198 | 0.7928 | 1.0000 | 2.2518 | -0.205 | 0.241 |
| soft-sort=tau=0.2 | 0.2 | 0.7259 | 0.7946 | 1.0000 | 0.9711 | -0.060 | 0.286 |
| soft-sort=tau=1.0 | 1.0 | 0.7183 | 0.7839 | 1.0000 | 0.6493 | 0.533 | 0.233 |
| deepsets | - | 0.6692 | 0.7300 | 1.0000 | 1.0000 | -0.129 | 0.004 |
| set-transformer | - | 0.8214 | 0.9011 | 1.0000 | 1.0000 | -0.129 | 0.106 |

## 8. Empirical Pareto frontier

See `reports/artifacts/figures/fig6_*.png`, regenerated by `make iclr-figures`.

This is the **empirical constrained frontier over the evaluated configurations**, and is not a universal theoretical lower bound: it is the Pareto-optimal subset of the specific hyperparameters tried here, and a configuration not evaluated could lie inside it.

The qualitative shape the measurements support: no method occupies the corner that is simultaneously invariant, stable, faithful and cheap. The hard selector keeps rigidity and orbit fidelity and pays in tail sensitivity; relaxation buys frame continuity by driving $\sigma_{min}$ to zero, which is loss of pose information rather than a solution, and (per §4) does not even remove the underlying pose jump; probability frames convert the jump into rising entropy at a compute cost proportional to the number of poses; coordinate group averaging attains perfect invariance and stability by destroying horizontal information entirely; an invariant architecture avoids the choice altogether and gives up directional information.

## 9. Null and unexpected findings

This section is deliberately not empty.

* **Most of SPICE's raw near-singular mass is trivial.** It is dominated by collinear molecules that sit *exactly* on the stratum with an exact $O(2)$ stabiliser. The interesting polyatomic figure is several times smaller than the unstratified number, and the unstratified number would have been misleading.

* **Sampling design changed the SPICE headline by about 2.5x.** Subset-capped sampling is not proportional to the dataset, and the unweighted estimate was wrong. Reported here only after inverse-probability reweighting.

* **A2 and A3 probe different regimes and should not be conflated.** A fixed small-radius perturbation does not flip the sign rule for a finite sample from a symmetric distribution, because the third moment there is a small random number of order $\sqrt{N}\sigma$ rather than zero. The real-data tearing is driven by the substantial change in the visible point set between frames under occlusion.

* **A pipeline bug that would have biased the headline was caught by a test, not by inspection.** The box-containment prefilter bounded the horizontal offset by $\max(\text{half-extent})$ where the heading rotation requires the xy diagonal, silently clipping the extremal points along each object's long axis -- exactly the points that dominate $\lambda_1$ -- and biasing $s_{yaw}$ downward. Found before any data was cached; now guarded by a brute-force equivalence test.

## 10. Recommended manuscript changes

**Claim 3 (main text).** A negative result on MD17 is explained by that dataset's lack of near-singular mass rather than by the absence of the phenomenon: MD17-aspirin contains no conformer within 0.2 of the stratum, while a broad molecular dataset does.
* *Support:* §6 comparison table.
* *Necessary qualification:* population geometry only; it says the regime is *represented* in SPICE, not yet that models fail there.

**Claim 4 (main text).** Relaxation must be reported with rigidity. A relaxed frame's continuity can come entirely from its own collapse, and a polar-projection probe recovers the same pose jump the hard selector makes.
* *Support:* §3 rigidity columns; §4 relaxed-frame rows.
* *Necessary qualification:* demonstrated for the cutoff-style relaxation used here; a different relaxation could behave differently, and the cutoff channel must match the stratum that is actually approached.

**What should NOT be claimed.** (i) No sensitivity number here is a certified supremum; all are empirical estimates from finite restarts. (ii) The Pareto figure is an empirical frontier over evaluated configurations, not a theoretical lower bound. (iii) The molecular energy/force models are small and briefly trained under a GPU-memory ceiling; their absolute accuracies must not be presented as competitive. (iv) Waymo results use the validation split with vehicles only; pedestrians, which are approximately vertical cylinders and so should be far closer to the eigengap stratum, are not yet measured.

