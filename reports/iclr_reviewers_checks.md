# Reviewer-style robustness checks

## Objection 1: "the tears are just sparse point clouds"

* Sparsity does matter on its own: Spearman(increment, 1/points) = 0.340. But the degeneracy effect does not weaken when point count is controlled for -- raw 0.071 versus pooled within-strata 0.101.
* Object-space localisation survives every control: raw 0.867, within point-count strata 0.849, within range strata 0.852, partial on all covariates 0.865.
* The class comparison is matched: 62,016 pairs at equal median point count and range still give a ratio of 4.51x.

## Objection 2: "the object actually rotated"

* **vehicles**: crops are heading-removed by construction. When the canonical pose moves more than 90 degrees the median annotated heading change is 0.022 degrees; Spearman(canonical increment, annotated heading increment) = 0.043.
* **pedestrians**: crops are heading-removed by construction. When the canonical pose moves more than 90 degrees the median annotated heading change is 0.181 degrees; Spearman(canonical increment, annotated heading increment) = -0.006.

## Objection 3: "these are steep continuous transitions, not tears"

Classification is three-way and events are never forced into jump-or-smooth; a genuinely ambiguous refinement trend is reported as unresolved.

* **vehicles**: {'smooth': 12, 'jump': 38} over 50 events (by origin: {'top': {'smooth': 5, 'jump': 20}, 'random>90': {'smooth': 7, 'jump': 18}}), resolutions [16, 32, 64, 128, 256, 512].
* **pedestrians**: {'smooth': 10, 'jump': 40} over 50 events (by origin: {'top': {'smooth': 1, 'jump': 24}, 'random>90': {'smooth': 9, 'jump': 16}}), resolutions [16, 32, 64, 128, 256, 512].

A substantial minority *are* smooth, and the randomly-sampled events are smooth more often than the extreme ones. Both are reported.

## Objection 4: "relaxation solves the discontinuity"

Three quantities are reported separately, never merged:

| method | raw frame $S$ p99 | projected pose $S$ p99 | fraction collapsed |
|---|---|---|---|
| yaw-hard-pca | 0.1201 | 4.866 | 0.00% |
| yaw-relaxed-eigengap(t=0.05) | 0.1158 | 4.288 | 0.15% |
| yaw-relaxed-sign(t=0.05) | 0.8473 | 271.6 | 8.40% |
| yaw-relaxed-sign(t=0.2) | 0.2954 | 12.12 | 30.08% |
| yaw-relaxed-joint(t=0.1) | 0.4699 | 59.08 | 16.94% |

The raw frame is quiet, the pose inside it is not, and the quietest frames are the ones that collapse. The temporal flip rate for the relaxed variants matches the hard selector's.

## Objection 5: "your downstream network simply does not care"

It depends on the task and model, and the four domains deliberately disagree:

* **Waymo retrieval**: localized information loss -- `relaxed-sign(t=0.3)` reaches R@1 0.3915 far from the stratum and 0.1216 near it.
* **PCam (exact C4)**: largely absorbed -- rho(rep,pred) = 0.033.
* **SPICE**: appears as a force-sensitivity tail after differentiating through the canonicalizer.
* **JetClass**: nearly free -- accuracy is flat across the temperature sweep while representation sensitivity falls by more than an order of magnitude.

The disagreement is part of the conclusion and is not averaged away.

## Objection 6: "the singularity score was cherry-picked"

The defence is structural. Candidate failure channels are **declared from each canonicalizer's construction**, in code, before any result is consulted; population mass is then reported for every declared channel including the ones that come back empty; only afterwards is the populated one labelled *active*. See `reports/active_strata.md`, which lists the eigenvalue-collision, orientation/sign, exact-stabiliser and sorting-tie channels per domain together with the reason each is a candidate.

Generated: `reports/active_strata.md` exists with the declared-channel table.

## Additional: a check of ours that failed

Reported because suppressing it would misrepresent the evidence.

* INCONCLUSIVE on the eigengap channel: occlusion does NOT move s_yaw more than matched IID thinning. A partially occluded vehicle is still elongated, so its eigengap stays large; this sweep is not a clean intervention on that stratum.
* flips are NOT specific to contiguous occlusion: matched IID thinning induces them at a comparable rate, so point removal per se destabilises the selector.

The A5 occlusion sweep is therefore not a clean intervention on the eigengap stratum. What survives from it is the localisation of sensitivity along paths with identity held fixed.

