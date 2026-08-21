## Final experimental recommendations

The experimental package is already strong. I would focus on the following remaining improvements, in priority order.

### 1. Make the common sensitivity metric fully explicit

The main results currently use method-specific notions such as adversarial frame sensitivity, object-space sensitivity, and Wasserstein sensitivity. Add one shared sensitivity metric that applies to every output type.

Treat deterministic outputs as Dirac measures and measure the change in the returned canonical-object distribution under a fixed-size input perturbation. Report for every method:

* median;
* p95 and p99;
* worst observed value;
* perturbation radius and norm;
* number of adversarial restarts.

Put this common sensitivity measure in the principal comparison table. Keep Jacobian norms and frame-specific quantities as secondary diagnostics.

### 2. Strengthen the empirical H1 frontier

Report the best-achieved invariance-plus-orbit defect under a sensitivity constraint:

[
\widehat F(L,\eta)
==================

\min_{\theta}
\left{
\widehat{\mathrm{Inv}}(\theta)+
\widehat{\mathrm{Orb}}(\theta):
S(\theta)\leq L,\
\mathrm{Identity}(\theta)\geq\eta
\right}.
]

Improve the current version by:

* sweeping method hyperparameters more densely;
* using several identity thresholds, such as (0.5,0.75,0.9,0.99);
* reporting both (\mathrm{Inv}+\mathrm{Orb}) and (\max(\mathrm{Inv},\mathrm{Orb}));
* checking whether the frontier changes under a denser sweep;
* showing which method occupies each section of the frontier.

Call this an **empirical constrained frontier**, not a universal lower bound.

### 3. Add direct within-family defect–sensitivity curves

H2 is most convincing when the same method is continuously adjusted from stable but inaccurate to accurate but unstable.

For each tunable family, plot:

[
\text{defect}
\quad\text{versus}\quad
\text{sensitivity}.
]

Use:

* soft-sort temperature;
* relaxed-frame cutoff or regularization;
* Boltzmann temperature;
* finite-frame size (K);
* group-grid resolution where relevant.

This avoids relying mainly on comparisons between fundamentally different methods.

### 4. Complete the soft-sort gap–temperature experiment

The corrected result shows that sensitivity does not globally scale as (1/\tau). Finish this analysis with a two-dimensional sweep over:

* score gap (\Delta);
* temperature (\tau).

Report heat maps for:

* orbit defect;
* invariance defect;
* adversarial sensitivity;
* entropy or permutation diffuseness.

Also test whether curves collapse when plotted against (\Delta/\tau). This could become one of the clearest demonstrations that approximation quality and conditioning depend jointly on temperature and distance to a tie.

### 5. Improve the probability-frame evaluation

The probabilistic metrics are now conceptually correct, but the Boltzmann result remains diffuse. For each temperature, report:

* mode recall;
* mode precision;
* total mass near valid stabilizer modes;
* mass outside all valid modes;
* minimum mass assigned to a recovered mode;
* normalized entropy;
* invariance defect;
* distributional sensitivity;
* compute cost.

Include these baselines:

* uniform distribution over the group grid;
* single-pose method;
* finite frame with matched output budget;
* ideal distribution supported uniformly on the known stabilizer modes.

The important result should be a frontier between **valid-mode concentration, coverage, invariance, and sensitivity**, rather than recall alone.

### 6. Analyze finite frames as a function of (K)

For each (K), report:

* number of distinct valid modes recovered;
* duplicate selections per mode;
* recall and precision;
* symmetry mass;
* invariance defect;
* sensitivity;
* runtime.

This will explain why (K=|\mathrm{Stab}|) does not necessarily produce full recall. It will also distinguish insufficient output capacity from poor energy ranking or grid discretization.

### 7. Separate intrinsic behavior from grid artifacts

Run convergence studies for SO(2)- and SO(3)-grid methods.

As grid density increases, track:

* invariance defect;
* mode recall and precision;
* Wasserstein sensitivity;
* entropy;
* runtime;
* finite-frame mode duplication.

This is particularly important for the finite frame’s relatively large invariance defect. Determine whether it results from the method itself, non-equivariant tie-breaking, or finite group discretization.

### 8. Show degeneracy-conditioned curves as the main evidence

Do not rely primarily on means over the entire dataset or sweep. For each method, plot metrics against normalized distance to the singular set:

* adversarial sensitivity;
* invariance defect;
* orbit defect;
* identity preservation;
* determinant and singular values;
* probability entropy and valid-mode mass.

Add p50, p95, and p99 conditional curves or bands. The most important empirical message is not merely that the methods differ on average, but **where their behavior deteriorates**.

### 9. Make the scaling-law analysis statistically robust

For the inverse-eigengap and inverse-moment fits, report:

* fitting interval;
* number and type of independent samples;
* slope;
* (R^2);
* residual plots;
* results across seeds;
* stability under removal of the smallest degeneracy values;
* stability under sweep-resolution changes.

Do not treat deterministic sweep points as fully independent statistical observations. Bootstrap at the level of independently generated objects or independent sweeps, not only individual nearby degeneracy points.

### 10. Strengthen the real-data connection to (\Sigma)

For ModelNet40:

* show the full normalized eigengap distribution;
* report the fraction of examples below several thresholds, not only (0.05);
* correlate eigengap with sensitivity within each category;
* control for category, point count, and shape scale;
* report category-stratified results;
* use paired confidence intervals.

A regression such as

[
\log S
======

\beta_0
-\beta_1\log(\text{eigengap})
+\text{category effects}
+\varepsilon
]

would be more informative than one pooled correlation.

### 11. Refine the population-mixture experiment

The failure probability under a mixture is expected to vary nearly linearly. Focus instead on the nontrivial distributional effects:

* p95 and p99 sensitivity;
* expected sensitivity;
* conditional value at risk;
* probability of exceeding several thresholds;
* full sensitivity histograms.

Use a denser grid of mixture weights near the point where the near-singular component begins entering the upper tail. Compare observed quantiles against the quantiles predicted directly from the two endpoint distributions.

This will show whether the result is simply mixture arithmetic or whether additional nonlinear behavior appears.

### 12. Improve the downstream experiment

Treat the current nearest-template task as a diagnostic probe, not as a general performance benchmark.

Add:

* class-balanced near- and far-(\Sigma) subsets;
* paired bootstrap confidence intervals;
* category-level accuracy;
* templates constructed separately in each method’s representation space;
* trained linear or small nonlinear probes;
* evaluation under unseen random rotations;
* worst-case rotation consistency;
* accuracy as a function of eigengap.

The most useful downstream question is:

> Does canonicalization improve rotation consistency, and how much class information is lost near degeneracy?

Since `no-canon` may retain the highest raw probe accuracy, report invariance and task performance jointly rather than implying that canonicalization necessarily improves accuracy.

### 13. Expand the temporal controls

For every temporal sequence, document exactly what changes between frames:

* measurement noise;
* point resampling;
* dropout;
* occlusion;
* point-order changes;
* true physical motion.

Report both:

* frame-space velocity;
* canonical-object change, preferably modulo the object stabilizer.

For relaxed frames, show velocity jointly with:

* determinant;
* smallest singular value;
* condition number.

The polar-projection experiment is strong; repeat it across several trajectories and noise levels to show that the reintroduced jump is systematic rather than one example.

### 14. Either strengthen MD17 or present it as a null result

The current MD17 differences are small and the correlation with eigengap is weak. Two defensible choices remain.

Strengthen it by deliberately constructing or selecting configurations with very small relevant spectral gaps, then measure:

* canonical-coordinate sensitivity;
* energy-gradient sensitivity;
* force discontinuity;
* stability of a differentiated downstream model.

Otherwise, explicitly present MD17 as a negative transfer result:

> The sampled aspirin trajectory contains too little near-degenerate mass for eigengap-conditioned instability to be prominent.

Do not use the current result as strong affirmative support.

### 15. Include compute–quality frontiers

For every method, report:

* wall-clock time;
* memory;
* number of group evaluations;
* number of returned poses;
* adversarial evaluation cost;
* scaling with point count and grid size.

Plot quality against compute:

* defect versus runtime;
* sensitivity versus runtime;
* symmetry mass versus runtime;
* recall versus number of group evaluations.

This is especially important when comparing one PCA decomposition with Boltzmann or finite-frame methods evaluating many poses.

### 16. Put uncertainty directly into the main results

Do not merely state that confidence intervals were computed. Show them in the principal tables and figures.

Use:

* stratified example-level bootstrap;
* seed-level variability;
* paired intervals for comparisons on the same inputs;
* multiple adversarial restarts;
* convergence bars for numerical optimization.

Three seeds alone should not be the main source of uncertainty estimation.

## Minimum experimental package before finalizing the paper

The essential remaining additions are:

1. one unified sensitivity column for all methods;
2. identity-thresholded H1 frontiers;
3. within-family defect–sensitivity curves;
4. a Boltzmann temperature frontier with valid-mode mass and precision;
5. finite-frame (K) and grid-resolution studies;
6. confidence intervals in all headline results;
7. class-balanced downstream evaluation;
8. compute–quality curves;
9. a clear decision to strengthen or demote the MD17 experiment.

After these changes, the experimental work would support a disciplined comparison of four observed outcomes: tearing, ill-conditioning, rigidity loss, and distributed pose uncertainty—without needing to rely on broad theoretical conclusions.
