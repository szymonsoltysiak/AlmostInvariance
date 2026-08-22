"""Experiment runners (phases 0-6 + improvement experiments H5/scaling/downstream)."""
from . import phase0_audit, phase1_synthetic, phase2_loops
from . import phase3_pointclouds, phase4_pose, phase5_molecular, phase6_temporal
from . import h5_mixture, scaling_laws, downstream, h1_envelope, frontiers
from . import spice_population, waymo_population, waymo_sensitivity, waymo_temporal
from . import spice_energy_force, paper_artifacts, waymo_retrieval, final_report
from . import waymo_intervention, pcam, jetclass, results_digest
from . import validate_results, waymo_class_comparison, seed_aggregate
from . import active_strata, final_figures, final_deliverables
from . import final_tables, sections, paper_figures

__all__ = [
    "phase0_audit", "phase1_synthetic", "phase2_loops",
    "phase3_pointclouds", "phase4_pose", "phase5_molecular", "phase6_temporal",
    "h5_mixture", "scaling_laws", "downstream", "h1_envelope", "frontiers",
    "spice_population", "waymo_population", "waymo_sensitivity", "waymo_temporal",
    "spice_energy_force", "paper_artifacts", "waymo_retrieval", "final_report",
    "waymo_intervention", "pcam", "jetclass", "results_digest", "validate_results", "waymo_class_comparison", "seed_aggregate", "active_strata", "final_figures", "final_deliverables", "final_tables", "sections", "paper_figures",
]
