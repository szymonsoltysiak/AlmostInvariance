# Almost Invariance: Experimental Validation

## Overview
This repository contains the code and experimental results validating the theoretical limits of invariant representations in machine learning.

**Note:** For the formal mathematical background, definitions, and proofs (Theorems 1–4) regarding the impossibility of continuous canonicalization, please refer to the included **`Almost_invariant_continuous_maps.pdf`**.

---

## `stabench`: the stability benchmark framework

The reproducible benchmark specified in `EXPERIMENTS_PLAN.md` is implemented in
the **`stabench/`** package. It measures how canonicalization methods trade
invariance, orbit fidelity, stability, frame rigidity, uncertainty, task
performance and compute across `SO(2)`, `Cₙ`, `SO(3)` and `Sₙ`.

```bash
# one-time setup
uv venv .venv && source .venv/bin/activate
uv pip install -r requirements.txt
python -m pytest                       # 61 unit/property/integration/regression tests

# run benchmarks (no downloads needed for phases 0,1,2,6)
python -m stabench.run phase1-all      # synthetic Pareto benchmark (SO2/SO3/C3/S6)
python -m stabench.run phase2          # loop / holonomy suite
python -m stabench.run phase0          # audit of the legacy experiments below
python -m stabench.run phase6          # temporal consistency
# or: make benchmark
```

Results (manifest, per-example + aggregate metrics, figures, `REPORT.md`) land in
`runs/<name>-<timestamp>/`. See **`RESULTS.md`** for a written summary of every
experiment and its findings, **`stabench/README.md`** for full usage, and
**`stabench/PLAN_COVERAGE.md`** for the point-by-point mapping to the plan.

The four experiments below are the original prototypes; `stabench` Phase 0 wraps
and re-measures them with the corrected metric suite.

---

## Experiment 1: The Stability-Accuracy Trade-off
**Objective:** Investigate how model stability (Lipshitz constraints) affects the ability to canonicalize Rotated MNIST digits.

### Methodology
* **Subject:** An Encoder-Decoder attempting to "upright" rotated digits.
* **Control:** Spectral Normalization ($\alpha$) controls the Lipschitz constant.
* **Metric:** Reconstruction Error (MSE) vs. Classification Accuracy.

### Key Findings
* **The Trade-off:** There is a fundamental conflict between stability and accuracy. 
* **Bounded Models:** Tighter constraints (low $\alpha$) improved stability but significantly degraded reconstruction quality and downstream accuracy.

---

## Experiment 2: Visualizing Topological "Tearing"
**Objective:** Validate **Theorem 1** by attempting to learn a canonical orientation for an object with $C_3$ symmetry (Equilateral Triangle).

### Methodology
* **Models:**
    * **Model A (Discontinuous):** Standard ReLU MLP (allowed to "tear" the function).
    * **Model B (Continuous):** Regularized Tanh MLP (forced to be smooth via Jacobian regularization).
* **Test:** Rotate the object $0^\circ \to 360^\circ$ and track the predicted orientation (modulo $120^\circ$).

### Key Findings
* **Model A (Success via Discontinuity):** Learned a **Piecewise Constant** pattern. It successfully canonicalized the object, maintaining a flat, stable output (near $0^\circ$) for the majority of inputs. However, to achieve this, it was forced to "snap" (jump) discontinuously to an equivalent frame ($120^\circ$) at specific boundaries.
* **Model B (Failure via Continuity):** Failed to canonicalize. Because it was forced to be smooth, the model could not "reset" the angle. Instead of a flat line, it produced a **continuous drifting wave** (oscillating failure), proving that strict continuity constraints make invariant mapping mathematically impossible for this symmetry group.

---

## Experiment 3: Analytic vs. Learned Slices
**Objective:** Validate **Theorem 4** regarding the instability of global sections (slices) for $SO(3)$.

### Methodology
* **Task:** Define a canonical frame for a 3D object.
* **Comparators:**
    * **PCA:** Analytic method using eigenvectors.
    * **PointNet:** Learned method trained on asymmetric tripods.
* **Stress Test:** Morph a 3D prism through a symmetric square state ($Width=1.0$).

### Key Findings
* **PCA (Analytic):** Exhibited massive **instability** (180° spikes) exactly at the symmetry point. Hard-coded rules failed when eigenvalues crossed.
* **PointNet (Learned):** Remained **stable**. The neural network smoothed over the topological ambiguity, trading exactness for stability.

---

## Experiment 3.2: Almost Invariance (Hard vs. Relaxed)
**Objective:** Demonstrate the "Relaxed" solution to the topological obstruction.

### Methodology
* **Comparison:**
    * **Hard Models:** Forced to output valid rotation matrices ($Norm=1$).
    * **Relaxed Models:** Allowed to output arbitrary matrices (Soft/Collapsed).
* **Metrics:** Frame Jump (Instability) and Frame Norm (Collapse).

### Key Findings
* **Hard Models:** Failed to maintain stability. They exhibited sharp "frame jumps" at symmetry points because they were forced to output a rigid frame. 
* **Relaxed Models:** Cured instability via **Geometric Collapse**. Instead of jumping, the model learned to "shrivel" the output vectors (Norm $\approx 0.6$, Det $\approx 0$) at symmetry points, passing continuously through the singularity.

---

## Usage
Run the following commands to reproduce the experiments.

### Experiment 1: Rotated MNIST
```bash
python -m exp1.train_classifier
python -m exp1.train_canonicalizer
python -m exp1.train_canonicalizer --alpha 1.5
python -m exp1.run_experiment
```

### Experiment 2: Topological Tearing (Triangles)
```bash
python -m exp2.train
python -m exp2.visualize
```

### Experiment 3: PCA vs. PointNet Stability
```bash
python -m exp3.train
python -m exp3.run_experiment
```

### Experiment 3.2: Relaxed vs. Hard Canonicalization
```bash
python -m exp3_2.train_relaxed
python -m exp3_2.run_comparison
```
