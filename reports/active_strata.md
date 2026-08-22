# Active singular strata across domains

Candidate failure channels are **declared from each canonicalizer's construction**, before any result is consulted, and population mass is then reported for every one of them -- including the ones that come back empty. Only afterwards is the populated channel labelled *active*.

This ordering is deliberate. It is what distinguishes

> possible singular strata $\neq$ empirically active singular strata

from a score chosen after the fact. Mass is the fraction of observations with the channel's normalised score below 0.02.

| domain | group / action | candidate channel | population near it | status | observed pathology |
|---|---|---|---|---|---|
| Waymo vehicles | yaw rotation SO(2) | eigenvalue collision | 0.100% | minor | - |
| Waymo vehicles | yaw rotation SO(2) | orientation/sign ambiguity | 5.277% | **active** | temporal pose tearing on 28.4% of steps; localised to s_joint (2.4x near vs far) |
| Waymo vehicles | yaw rotation SO(2) | either (joint) | 5.374% | minor | - |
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

## Why each channel is a candidate

**Waymo vehicles** — canonicalizer: leading horizontal PCA axis + third-moment sign rule

* `eigenvalue collision` — lambda_1 = lambda_2: the leading horizontal axis is undefined. Mass: 0.100%
* `orientation/sign ambiguity` — an eigenvector has no sign; the third-moment tie-break vanishes. Mass: 5.277% **(active)**
* `either (joint)` — distance to whichever of the two is nearer; DERIVED from the two above, so it cannot be the active channel itself. Mass: 5.374%

**Waymo pedestrians** — canonicalizer: leading horizontal PCA axis + third-moment sign rule

* `eigenvalue collision` — near-cylindrical objects approach horizontal isotropy. Mass: 0.100%
* `orientation/sign ambiguity` — same sign rule, same failure locus. Mass: 5.277% **(active)**
* `either (joint)` — nearer of the two; DERIVED, not an independent channel. Mass: 5.374%

**SPICE molecules** — canonicalizer: ordered PCA axes + odd-moment orientation rule

* `eigenvalue collision (l1=l2)` — the two largest principal axes become interchangeable. Mass: 0.403%
* `eigenvalue collision (l2=l3)` — the two smallest principal axes become interchangeable. Mass: 0.629%
* `orientation/sign ambiguity` — the odd moment fixing each axis' sign vanishes. Mass: 25.786% **(active)**
* `exact stabiliser (collinear)` — a linear molecule has an exact O(2) stabiliser: undefined, not merely ill-conditioned. Mass: 0.172%

**MD17 aspirin** — canonicalizer: ordered PCA axes + odd-moment orientation rule

* `PCA gap (min of l1=l2, l2=l3)` — same construction as SPICE, single rigid molecule. Mass: 0.000%

**PatchCamelyon patches** — canonicalizer: highest-scoring quarter turn

* `orientation score tie` — two quarter turns score equally, so the argmax is undefined. Mass: 8.100% **(active)**

**JetClass jets** — canonicalizer: sort particles by transverse momentum

* `sorting tie` — adjacent sort keys coincide, so the ordering is undefined. Mass: 100.000% **(active)**

## What the table supports, and what it does not

The same obstruction is present in every row: each canonicalizer has a
locus where its choice is undefined. What differs across rows is how much
probability mass the data places near each locus, and that is a property of the
dataset rather than of the theory.

Two rows make the point sharpest. Waymo vehicles and Waymo pedestrians run
through the **identical** pipeline with the identical canonicalizer, so their
candidate channels are the same by construction; only the object class differs,
and the eigenvalue-collision channel is populated several times more often for
pedestrians. Conversely MD17-aspirin and SPICE share a canonicalizer too, and
aspirin's population near the stratum is essentially nil.

What this does **not** support is any claim that one channel is the singularity,
or that a channel found empty here is empty in general. An empty cell is a
statement about this dataset and this preprocessing, nothing more.