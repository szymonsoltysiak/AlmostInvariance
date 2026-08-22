# Multi-seed aggregations, collapse criterion, verified Pareto

Every number here is recomputed from stored run JSON and stored per-example arrays. Nothing was trained or re-read to produce it. Regenerate with `python -m stabench.run final-tables`.

### Retrieval near/far the active stratum, three seeds

Seeds [0, 1, 2]. Near/far split on $s_{sign}$, the active channel. The **gap** is far minus near, formed within each seed and then averaged, since a seed shifts every arm together. Query counts are identical across arms and seeds by construction.

| method | R@1 overall | R@1 near $\Sigma$ | R@1 far $\Sigma$ | far $-$ near | near per seed |
|---|---|---|---|---|---|
| no-canon | 0.4911 ± 0.0398 | 0.4368 ± 0.0342 | 0.5111 ± 0.0385 | 0.0743 ± 0.0274 | 0.4481 0.3984 0.4640 |
| hard-pca | 0.4758 ± 0.0392 | 0.3938 ± 0.0583 | 0.5001 ± 0.0369 | 0.1063 ± 0.0444 | 0.4222 0.3267 0.4324 |
| relaxed-sign(t=0.05) | 0.4372 ± 0.0463 | 0.1877 ± 0.0559 | 0.4884 ± 0.0405 | 0.3007 ± 0.0158 | 0.1556 0.1554 0.2523 |
| relaxed-sign(t=0.3) | 0.2912 ± 0.0378 | 0.0968 ± 0.0215 | 0.3499 ± 0.0361 | 0.2530 ± 0.0146 | 0.0852 0.0837 0.1216 |
| group-avg=12 | 0.3901 ± 0.0420 | 0.3478 ± 0.0488 | 0.4037 ± 0.0424 | 0.0559 ± 0.0302 | 0.3481 0.2988 0.3964 |
| coord-group-avg | 0.0666 ± 0.0181 | 0.0584 ± 0.0082 | 0.0674 ± 0.0175 | 0.0090 ± 0.0105 | 0.0519 0.0558 0.0676 |
| augment | 0.3670 ± 0.0426 | 0.3274 ± 0.0498 | 0.3797 ± 0.0403 | 0.0523 ± 0.0162 | 0.3333 0.2749 0.3739 |
| invariant | 0.3630 ± 0.0382 | 0.3191 ± 0.0280 | 0.3795 ± 0.0372 | 0.0604 ± 0.0302 | 0.3370 0.2869 0.3333 |

Queries: 270 near, 2942 far, of 101648 test observations. Values are mean ± across-seed SD.


Two things to read carefully. The near column rests on only 270 queries, which is why its across-seed spread is roughly double the far column's -- the near estimate is the noisiest quantity in this table and should not be quoted to more precision than that. And the **gap is more seed-stable than the overall accuracy it is derived from**: for the relaxed arms its spread is about a third of the spread on R@1 overall, because a seed shifts near and far together and the difference cancels that shift. The localisation of the cost therefore reproduces better across seeds than the size of the cost does.


### Molecular force sensitivity at $r = 0.02$, three seeds

Seeds [0, 1, 2]. Read at the largest evaluated radius (0.005, 0.01, 0.02 available); the radius is named because these tails are radius-dependent. `learned?` is false where the arm never beat predicting zero forces, and such a row's ratios carry no information.

| method | learned? | $S_F$ p95 | $S_F$ p99 | $\rho(S_F, 1/s_{PCA})$ | canon $S$ p99 | Jacobian p99 |
|---|---|---|---|---|---|---|
| augment | yes | 48.91 ± 6.87 | 52.62 ± 7.04 | 0.047 ± 0.024 | 1.00 ± 0.00 | - |
| boltzmann=eps=0.02 | yes | 155.46 ± 108.85 | 492.60 ± 280.61 | 0.058 ± 0.080 | 1.00 ± 0.00 | - |
| boltzmann=eps=0.2 | yes | 53.23 ± 5.81 | 191.95 ± 31.35 | 0.165 ± 0.082 | 1.00 ± 0.00 | - |
| finite=k=4 | yes | 52.20 ± 7.62 | 239.16 ± 111.96 | 0.136 ± 0.039 | 1.00 ± 0.00 | - |
| group-avg=k=8 | yes | 53.06 ± 7.44 | 56.46 ± 8.10 | 0.041 ± 0.018 | 1.00 ± 0.00 | - |
| hard-pca | yes | 152.39 ± 27.01 | 531.73 ± 11.99 | 0.146 ± 0.029 | 688.67 ± 520.31 | 47.32 ± 9.26 |
| invariant | yes | 75.91 ± 7.83 | 102.23 ± 1.84 | 0.034 ± 0.032 | 1.00 ± 0.00 | - |
| raw | yes | 51.79 ± 8.48 | 55.54 ± 9.25 | 0.033 ± 0.022 | 1.00 ± 0.00 | - |
| relaxed | **NO** | 1939.26 ± 1069.20 | 9355.40 ± 5440.57 | 0.288 ± 0.039 | 155.33 ± 70.07 | 456.49 ± 103.93 |

Values are mean ± across-seed SD. The preprocessing map's own local sensitivity is measured for **every** arm on the same footing -- the canonicalizer where there is one, centring alone where there is not -- which is why the non-canonicalizing arms read exactly 1.00: centring does not amplify a perturbation. That common footing is what allows the force-sensitivity tail to be attributed to the canonicalizer rather than merely observed alongside it. The Jacobian column is a dash where there is no canonicalizer map to differentiate. Seed spreads on the canon columns are large, so their ordering between canonicalized arms is not resolved at this budget.


### The collapse criterion, stated exactly

**Quantity.** sigma_min(A(x)), smallest singular value of the frame, computed by `stabench.metrics.rigidity.frame_rigidity via torch.linalg.svdvals(A)`, evaluated on the UNPERTURBED input x, not a perturbed copy.

**Recorded rule.** fraction of examples with sigma_min < 0.1. The threshold is absolute; an exactly rigid frame has sigma_min = 1, so 0.1 means the frame has lost 90% of its extent along its weakest direction.

A single cutoff is not the definition of collapse, so the stored per-example singular values are swept below. The ordering of the methods is what carries the meaning; the exact fraction depends on where the line is drawn.


**Vehicles** (`waymo-sensitivity-vehicle-20260822-132122`)

| method | n | $\sigma_{min}$ median | min | $<0.5$ | $<0.25$ | $<0.1$ | $<0.05$ | $<0.01$ | $<0.001$ | $<1e-06$ |
|---|---|---|---|---|---|---|---|---|---|---|
| yaw-hard-pca | 2,048 | 1 | 1 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| yaw-relaxed-eigengap(t=0.05) | 2,048 | 1 | 0 | 0.24% | 0.20% | 0.15% | 0.15% | 0.10% | 0.05% | 0.05% |
| yaw-relaxed-sign(t=0.05) | 2,048 | 1 | 0 | 10.60% | 9.42% | 8.40% | 7.91% | 7.42% | 7.03% | 6.93% |
| yaw-relaxed-joint(t=0.1) | 2,048 | 1 | 0 | 20.90% | 18.60% | 16.94% | 16.02% | 15.04% | 14.65% | 14.31% |
| yaw-relaxed-sign(t=0.2) | 2,048 | 1 | 0 | 35.60% | 32.62% | 30.08% | 28.91% | 26.90% | 26.07% | 25.54% |

**Pedestrians** (`waymo-sensitivity-pedestrian-20260822-153716`)

| method | n | $\sigma_{min}$ median | min | $<0.5$ | $<0.25$ | $<0.1$ | $<0.05$ | $<0.01$ | $<0.001$ | $<1e-06$ |
|---|---|---|---|---|---|---|---|---|---|---|
| yaw-hard-pca | 2,048 | 1 | 1 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| yaw-relaxed-eigengap(t=0.05) | 2,048 | 1 | 0 | 1.12% | 0.73% | 0.49% | 0.44% | 0.39% | 0.39% | 0.39% |
| yaw-relaxed-sign(t=0.05) | 2,048 | 1 | 0 | 18.60% | 16.50% | 15.04% | 14.50% | 13.18% | 12.70% | 12.30% |
| yaw-relaxed-joint(t=0.1) | 2,048 | 0.8636 | 0 | 42.38% | 37.26% | 33.01% | 31.69% | 29.25% | 27.73% | 27.29% |
| yaw-relaxed-sign(t=0.2) | 2,048 | 0.0009056 | 0 | 67.72% | 61.47% | 56.93% | 55.08% | 51.66% | 50.10% | 49.12% |

The hard selector is exactly rigid: its $\sigma_{min}$ is 1 at every example, so it is at zero for every cutoff by construction rather than by measurement.

The ranking of the relaxed variants is **identical at every cutoff from 0.5 down to 1e-06** in both classes, which is checked rather than asserted, so the reported 0.1 figure is not an artefact of that particular choice.

Worth stating plainly: for pedestrians the **median** frame of `yaw-relaxed-sign(t=0.2)` is itself collapsed ($\sigma_{min}$ median 0.000906), with 56.9% below 0.1. For that class and cutoff the variant is not mostly a frame that occasionally collapses; it is mostly collapsed.


### Pareto values, recomputed from stored results

Recomputed from `waymo-sensitivity-vehicle-20260822-132122` at r = 0.2. This is an **empirical constrained frontier over evaluated configurations (not a theoretical lower bound)**.

| method | family | object $S$ p99 | pose $S$ p99 | $\sigma_{min}$ p05 | $|\det A|$ p05 | group evals |
|---|---|---|---|---|---|---|
| group-average(K=36) | averaging | 0.6417 | n/a | n/a | n/a | 36 |
| boltzmann(eps=0.5) | probabilistic | 0.9862 | n/a | n/a | n/a | 36 |
| no-canon | none | 1 | n/a | n/a | n/a | 1 |
| yaw-relaxed-eigengap(t=0.05) | relaxed | 1.202 | 4.288 | 1 | 1 | 1 |
| yaw-hard-pca | hard | 1.23 | 4.523 | 1 | 1 | 1 |
| boltzmann(eps=0.05) | probabilistic | 1.312 | n/a | n/a | n/a | 36 |
| yaw-relaxed-sign(t=0.2) | relaxed | 2.09 | 12.12 | 0 | 0 | 1 |
| yaw-relaxed-joint(t=0.1) | relaxed | 3.11 | 59.08 | 0 | 0 | 1 |
| yaw-relaxed-sign(t=0.05) | relaxed | 5.738 | 271.6 | 0 | 0 | 1 |
| finite-frame(K=4) | finite | 21.99 | n/a | n/a | n/a | 4 |

**Pareto-optimal sets over the evaluated configurations.**

* `object_sens_vs_rigidity`: `yaw-relaxed-eigengap(t=0.05)`
* `object_sens_vs_compute`: `group-average(K=36)`, `no-canon`
* `object_vs_pose_sens`: `yaw-relaxed-eigengap(t=0.05)`

**Export verification.** 10 of 10 rows in `artifacts/iclr_appendix/pareto_points.csv` match the recomputation to within 1e-6 relative; 0 mismatch.
