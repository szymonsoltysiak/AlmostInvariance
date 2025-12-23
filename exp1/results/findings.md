# Experiment 1 Summary: The Stability-Accuracy Trade-off Curve

## 1. Objective & Hypothesis
* **Objective:** Investigate the relationship between model stability (enforced via Spectral Normalization) and canonicalization performance on Rotated MNIST.
* **Hypothesis:** Varying the Lipschitz constraint (via the $\alpha$ parameter) will impact the model's ability to minimize reconstruction error and maintain classification accuracy.

## 2. Methodology

### The Models
1.  **The Canonicalizer (Subject):**
    * **Architecture:** An Encoder-Decoder network (`ScaledSpecNormConv2d`).
    * **Mechanism:** Takes a randomly rotated MNIST digit $x_{rot}$ and attempts to output the upright version $x_{canon}$.
    * **Control Variable ($\alpha$):** **Spectral Normalization** scaled by $\alpha$ controls the Lipschitz constant of the layers.
        * `alpha=None`: No spectral normalization (Standard Conv2d).
        * `alpha=X`: Scaled spectral normalization applied to weights (e.g., 0.5, 1.0, 5.0).
2.  **The Judge (Evaluator):**
    * **Architecture:** A standard CNN Classifier (`SimpleClassifier`).
    * **Training:** Pre-trained on **standard upright MNIST**.
    * **Role:** Evaluates if the output of the Canonicalizer is recognizable as the correct digit.

### The Evaluation Metrics
* **Reconstruction Error (MSE):** The mean squared error between the model output and the target upright image.
* **Downstream Accuracy:** The accuracy of the pre-trained classifier on the canonicalized images.
* **Empirical Lipschitz Constant:** Measured by perturbing input images with noise ($\epsilon$) and calculating the ratio of output change to input change: $\frac{||f(x) - f(x+\epsilon)||}{||(x) - (x+\epsilon)||}$.

## 3. Key Findings

### A. Performance of Unbounded Models (`alpha=None`)
* **High Performance:** The model without spectral normalization achieved the highest downstream classification accuracy and the lowest reconstruction error (MSE).
* **High Sensitivity:** This model exhibited a significantly higher empirical Lipschitz constant compared to the bounded models, indicating it is more sensitive to small input perturbations.

### B. The Impact of Varying $\alpha$
* **Trend with Finite $\alpha$:** For models where spectral normalization was applied:
    * **Lower $\alpha$ (Tighter Constraint):** Resulted in lower empirical Lipschitz constants (higher stability) but generally worse MSE and classification accuracy.
    * **Higher $\alpha$ (Looser Constraint):** As $\alpha$ increased, the empirical Lipschitz constant rose, and performance (Accuracy/MSE) typically improved, approaching the performance of the unbounded model.
* **The "None" Distinction:** The `alpha=None` case behaves distinctly from the finite $\alpha$ trend, representing a unique operating point where the network prioritizes minimizing reconstruction loss without any explicit architectural constraints on layer-wise continuity.

## 4. Conclusion
The experiment highlights a trade-off where strictly constraining the model's Lipschitz constant (via low $\alpha$) reduces its ability to accurately canonicalize rotated digits.