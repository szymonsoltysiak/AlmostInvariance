# Experiment 3 Summary: PCA vs. Learned Slices (The "Pointwise" Solution)

## 1. Objective & Hypothesis
* **Objective:** Validate **Theorem 4** (Existence via Geometric Slices), which posits that defining a canonical frame for rotation (a "slice") is possible pointwise but must be discontinuous (unstable) for topologically non-trivial groups like $SO(3)$.
* **Hypothesis:**
    * **Analytic Methods (PCA):** Will achieve perfect canonicalization but fail catastrophically (instability/jumps) near symmetry points.
    * **Learned Methods (PointNet):** Will approximate the slice continuously, smoothing over instabilities to remain stable.

## 2. Methodology

### The Models
1.  **Method 1: Classical PCA (Analytic Slice)**
    * **Mechanism:** Aligns objects based on the eigendecomposition of their covariance matrix.
    * **Ambiguity Resolution:** Hard-coded rules (e.g., "Max eigenvector must be positive", "Determinant must be +1") are used to force a unique frame.
2.  **Method 2: PointNet (Learned Slice)**
    * **Mechanism:** A neural network (PointNet) trained to regress a continuous 6D rotation representation from the point cloud.
    * **Training:** Trained on an **Asymmetric Tripod** dataset to learn a robust, unambiguous orientation (solving the "Head vs. Tail" problem).

### The Stress Test (Theorem 4 Validation)
To visualize instability, we designed a **Morphing Prism** trajectory:
* **Object:** A 3D rectangular prism with dimensions $L=1.0$, $H=0.5$.
* **Trajectory:** The Width ($W$) is slowly varied from **0.8** to **1.2**.
* **Symmetry Point:** At Step 50, $W = 1.0$ (perfect square prism). Here, eigenvalues cross ($L=W$), and the mathematical definition of the principal axis becomes ambiguous.
* **Metric:** **Frame Jump (Geodesic Distance)** — the angular difference between the predicted orientation at step $t$ and step $t-1$.

## 3. Key Findings

### A. Stability (Theorem 4 Validation)
* **PCA (Analytic):** Confirmed Discontinuity.
    * At the exact moment the prism became square (Step 50), PCA exhibited a massive **180° spike**.
    * **Reason:** The eigenvectors swapped instantly as Width became larger than Length. This confirms that analytic slices forces a topological "jump" at symmetry boundaries.
* **PointNet (Learned):** Confirmed Stability.
    * The network showed **no spike** and remained stable throughout the transition.
    * **Reason:** Neural networks are continuous functions. Instead of snapping, the model smoothed over the ambiguity, trading exactness for topological stability.

### B. Quality (Accuracy Check)
We evaluated both models on disjoint test sets:
1.  **Asymmetric Tripod (Ambiguity Test):**
    * **PCA:** High Error (**~126°**). Failed to resolve sign ambiguity (flipped the object upside down 50% of the time).
    * **PointNet:** Low Error (**~9°**). Successfully learned to identify unique features (e.g., "short leg is Z-axis").
2.  **Symmetric Prism (Symmetry Limit):**
    * Both methods showed non-zero error (~30°), confirming that perfect symmetry represents a fundamental limit where no unique frame exists.

## 4. Conclusion
The experiment successfully validated **Theorem 4**. It demonstrated that while analytic methods (PCA) are mathematically precise, they are topologically brittle, causing dangerous instability. Learned methods (PointNet) offer a superior practical solution by providing continuous, stable approximations ("Approximate Canonicalization") while also solving sign ambiguities that classical methods cannot.