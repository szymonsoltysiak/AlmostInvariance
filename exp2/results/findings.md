# Experiment 2 Summary: Visualizing Topological "Tearing"

## 1. Objective & Hypothesis
* **Objective:** Validate **Theorem 1** (Impossibility of Continuous Canonicalization), which posits that for objects with non-trivial symmetry groups (like an equilateral triangle), a canonicalization map cannot be both **invariant** (correct) and **continuous** (smooth).
* **Hypothesis:**
    * **Discontinuous Models (Standard MLP):** Will succeed in canonicalizing the object but must exhibit sharp "jumps" (discontinuities) when the symmetry repeats.
    * **Forced-Continuous Models (Regularized MLP):** Will fail to canonicalize. If forced to be smooth, the model will collapse to a trivial solution (e.g., Identity) to avoid the topological obstruction.

## 2. Methodology

### The Models
1.  **Model A: The Discontinuous Learner (ReLU)**
    * **Architecture:** Standard MLP with **ReLU** activations (allows for sharp, piecewise linear functions).
    * **Constraint:** No smoothness constraints. The model is free to "tear" the mapping.
2.  **Model B: The Continuous Learner (Tanh + Regularization)**
    * **Architecture:** MLP with **Tanh** activations (inherently smooth).
    * **Constraint:** Trained with **Jacobian Regularization** to penalize high-frequency changes, physically preventing the infinite gradient required for a "jump."

### The Stress Test (The "Sweep")
To visualize the topology, we performed a rotational sweep:
* **Object:** An Equilateral Triangle ($C_3$ symmetry) centered at the origin.
* **Trajectory:** The triangle is rotated sequentially from $\theta = 0^\circ$ to $360^\circ$.
* **Metric:** **Canonical Orientation** — The absolute orientation of the output triangle (modulo $120^\circ$).
    * *Success Criterion:* A flat horizontal line (Output is constant regardless of Input).
    * *Failure Criterion:* A diagonal line (Output rotates with Input).

## 3. Key Findings

### A. Model A (Validation of Discontinuous Canonicalization)
* **Visual Pattern:** **"Sawtooth" Wave.**
* **Behavior:** The model successfully maintained a constant output orientation (horizontal line) for most angles. However, at specific symmetry boundaries ($60^\circ, 180^\circ, 300^\circ$), the prediction "snapped" discontinuously to a new valid orientation.
* **Conclusion:** Invariance was achieved, but **discontinuity was required**. The model effectively "tore" the manifold to solve the task.

### B. Model B (Validation of Topological Obstruction)
* **Visual Pattern:** **Diagonal / Identity Ramp.**
* **Behavior:** The model produced a smooth output that tracked the input rotation almost perfectly ($Output \approx Input$).
* **Reason:** Because it was forbidden from jumping (tearing), the model could not reset the angle. It was forced to default to the identity map (doing nothing).
* **Conclusion:** **Canonicalization failed.** This confirms that strict continuity constraints make invariant mapping mathematically impossible for this symmetry group.

## 4. Conclusion
The experiment empirically validated **Theorem 1**. It demonstrated a fundamental trade-off: one must choose between **invariance** (Model A) and **continuity** (Model B).
* **Model A** showed that neural networks *can* canonicalize symmetric objects, but only by learning discontinuous functions that are sensitive to boundaries.
* **Model B** showed that "smoothing" a canonicalizer destroys its utility, causing it to collapse into a trivial identity mapping.