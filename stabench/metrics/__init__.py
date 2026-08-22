"""Metric suite for stable approximate canonicalization."""
from .defects import identity_preservation, invariance_defect, orbit_defect
from .degeneracy import SCORES as DEGENERACY_SCORES
from .degeneracy import NORMALIZED_SCORES as NORMALIZED_DEGENERACY_SCORES
from .degeneracy import (
    image_orientation_angle,
    image_orientation_score,
    structure_tensor,
    so2_moment_score,
    so2_moment_score_normalized,
    so3_eig_gap_normalized,
    so3_eig_gap_score,
    so3_orientation_moment_score,
    sorting_gap_normalized,
    sorting_gap_score,
)
from .probframe import (
    adversarial_wasserstein_sensitivity,
    effective_modes,
    effective_support,
    expected_sample_orbit_defect,
    mode_recall_precision,
    normalized_entropy,
    pose_entropy,
    symmetry_mass,
    valid_coverage,
    wasserstein_sensitivity,
    weight_perplexity,
)
from .pose_stability import (discrete_distance, distribution_stability,
                             frame_yaw_angle, jump_rates,
                             permutation_distance, pose_sensitivity,
                             projected_pose_sensitivity, so3_distance,
                             temporal_pose_increments, yaw_distance,
                             yaw_pose_sensitivity)
from .rigidity import frame_rigidity
from .sensitivity import (
    adversarial_sensitivity,
    jacobian_sensitivity,
    random_sensitivity,
    robust_object_sensitivity,
)

__all__ = [
    "invariance_defect", "orbit_defect", "identity_preservation",
    "random_sensitivity", "jacobian_sensitivity", "adversarial_sensitivity",
    "robust_object_sensitivity",
    "so2_moment_score", "so3_eig_gap_score", "so3_orientation_moment_score",
    "sorting_gap_score", "DEGENERACY_SCORES", "NORMALIZED_DEGENERACY_SCORES",
    "so2_moment_score_normalized", "so3_eig_gap_normalized", "sorting_gap_normalized",
    "image_orientation_score", "image_orientation_angle", "structure_tensor",
    "frame_rigidity",
    "pose_sensitivity", "yaw_pose_sensitivity", "projected_pose_sensitivity",
    "distribution_stability", "temporal_pose_increments", "jump_rates",
    "yaw_distance", "so3_distance", "permutation_distance",
    "discrete_distance", "frame_yaw_angle",
    "pose_entropy", "normalized_entropy", "effective_support",
    "weight_perplexity", "effective_modes", "valid_coverage",
    "symmetry_mass", "wasserstein_sensitivity", "adversarial_wasserstein_sensitivity",
    "expected_sample_orbit_defect", "mode_recall_precision",
]
