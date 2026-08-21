"""Phase 0: audit of the existing experiments.

For each legacy experiment we (a) state what mathematical object the model
returns and whether its post-processing is discontinuous / on-orbit / directly
measured for invariance, and (b) re-measure the *same* toy setups with the
corrected metric suite.  Learned checkpoints are wrapped when present so raw and
post-projection outputs are both exposed; otherwise the analytic/relaxed
corrected baselines still run.
"""
from __future__ import annotations

import os

import torch

from .. import report
from ..datasets import cyclic_shape, prism_morph, so3_cloud
from ..eval import evaluate_method, strip_tensors
from ..groups import SO3, Cyclic
from ..methods import (
    CyclicMomentAlignment, LearnedPose6D, LearnedRelaxedMatrix, PCAFrameSO3,
    SO3RelaxedFrame,
)
from ..metrics import so3_eig_gap_score
from ..reproducibility import RunManifest

# Static audit of each legacy experiment (object type / hazards), from the code.
AUDIT_CARDS = {
    "exp1_rotated_mnist": {
        "returns": "canonical object (image) via encoder-decoder",
        "post_processing": "sigmoid output; no group projection",
        "on_orbit": "NO -- output is a free image, not constrained to the rotation orbit",
        "invariance_measured": "NO (only reconstruction MSE + downstream accuracy)",
        "stability_reported": "average-case empirical Lipschitz (random FD) only",
        "theorem_hypotheses_apply": "per-layer spectral norm is NOT a network Lipschitz bound",
        "correction": "add direct invariance/orbit defects, Jacobian+adversarial "
                      "sensitivity, calibrated image-rotation orbit search, and "
                      "explicit class-template-collapse detection",
    },
    "exp2_triangle": {
        "returns": "pose selector (2D vector -> angle), then canonical object",
        "post_processing": "normalize raw 2D vector; atan2; display mod 120",
        "on_orbit": "YES for the hard aligner (rotation of input)",
        "invariance_measured": "indirectly (symmetric loss); not as a defect",
        "stability_reported": "qualitative (visual wave vs steps)",
        "theorem_hypotheses_apply": "ReLU net is continuous -- jumps come from "
                                    "near-zero normalisation / branch selection, "
                                    "NOT from ReLU being discontinuous",
        "correction": "save raw 2D output, its norm, normalized vector, angle, and "
                      "final object SEPARATELY; measure Inv/Orb; plot RAW pose "
                      "without modulo display so tears are not manufactured",
    },
    "exp3_so3": {
        "returns": "rigid frame (6D->SO(3)) for PointNet; eigen-frame for PCA",
        "post_processing": "Gram-Schmidt to SO(3) (net); sign+det fix (PCA)",
        "on_orbit": "YES (proper rotation applied to cloud)",
        "invariance_measured": "NO (only step-to-step frame jump)",
        "stability_reported": "worst-case-ish (consecutive-step jump) on ONE path",
        "theorem_hypotheses_apply": "1D crossing only; needs eigen-gap conditioning "
                                    "and closed loops for holonomy",
        "correction": "record pre/post-projection outputs, eigenvalue gaps and "
                      "orientation moments, stabilizer-aware errors, and loops",
    },
    "exp3_2_hard_vs_relaxed": {
        "returns": "relaxed (unconstrained) 3x3 matrix frame",
        "post_processing": "none (raw matrix)",
        "on_orbit": "NO near symmetry (frame collapses, det->0)",
        "invariance_measured": "NO (only frame jump + norm)",
        "stability_reported": "frame jump + norm over one morph path",
        "theorem_hypotheses_apply": "matches Construction 6.2 collapse; needs full "
                                    "SVD spectrum, orthogonality, det, orbit defect",
        "correction": "measure full rigidity spectrum (orthogonality defect, det, "
                      "sigma_min/max, kappa), orbit defect, and downstream utility",
    },
}


def _maybe_net(path, ctor, device):
    if os.path.exists(path):
        try:
            net = ctor().to(device)
            net.load_state_dict(torch.load(path, map_location=device))
            net.eval()
            return net
        except Exception as e:
            print(f"  (could not load {path}: {e})")
    return None


def run(*, seed=0, device=None, out_root="runs", quick=False):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = dict(experiment="phase0_audit", seed=seed, device=device)
    man = RunManifest("phase0-audit", cfg, seed, root=out_root)
    man.save_json(AUDIT_CARDS, "audit_cards.json")
    gen = torch.Generator(device=device).manual_seed(seed)

    corrected = {}

    # -- exp2: C3 triangle, corrected measurement of the analytic aligner ---
    g3 = Cyclic(3)
    x2, _ = cyclic_shape(64, n=3, asym=0.3, noise=0.01, device=device, generator=gen)
    r2 = evaluate_method(CyclicMomentAlignment(3), g3, x2, degeneracy_fn=None,
                         do_jacobian=True, do_adversarial=True, generator=gen)
    corrected["exp2_C3_hard"] = strip_tensors(r2)

    # -- exp3 / exp3.2: SO(3) prism + tripod, PCA/relaxed + learned wrappers -
    gso3 = SO3()
    x3, _ = so3_cloud(48, 256, eig_gap=0.3, orient=1.0, noise=0.01,
                      device=device, generator=gen)
    for name, method in [("exp3_PCA_hard", PCAFrameSO3()),
                         ("exp3_2_relaxed_analytic", SO3RelaxedFrame(0.05))]:
        corrected[name] = strip_tensors(evaluate_method(
            method, gso3, x3, degeneracy_fn=so3_eig_gap_score,
            do_jacobian=False, do_adversarial=False, generator=gen))

    # wrap learned checkpoints if the user has trained them
    try:
        from common.models import PointNetReg, PointNetRelaxed
        net_hard = _maybe_net("exp3/pointnet_slice.pth", PointNetReg, device)
        if net_hard is not None:
            corrected["exp3_PointNet_learned"] = strip_tensors(evaluate_method(
                LearnedPose6D(net_hard, gso3), gso3, x3, degeneracy_fn=so3_eig_gap_score,
                do_jacobian=False, do_adversarial=False, generator=gen))
        net_relaxed = _maybe_net("exp3_2/pointnet_relaxed.pth", PointNetRelaxed, device)
        if net_relaxed is not None:
            corrected["exp3_2_PointNet_relaxed"] = strip_tensors(evaluate_method(
                LearnedRelaxedMatrix(net_relaxed, gso3), gso3, x3,
                degeneracy_fn=so3_eig_gap_score,
                do_jacobian=False, do_adversarial=False, generator=gen))
    except Exception as e:
        print(f"  (legacy model wrapping skipped: {e})")

    man.save_json(corrected, "corrected_measurements.json")

    # -- audit report -------------------------------------------------------
    lines = []
    for exp, card in AUDIT_CARDS.items():
        lines.append(f"### {exp}\n")
        for k, v in card.items():
            lines.append(f"- **{k}**: {v}")
        lines.append("")
    old_vs_new = ("Old conclusions relied on reconstruction loss / a single jump "
                  "curve.  Corrected measurements add direct invariance and orbit "
                  "defects, three-level sensitivity, degeneracy conditioning and "
                  "full frame rigidity.  Key corrected numbers are in "
                  "`corrected_measurements.json`.")
    report.write_markdown(man.path("AUDIT_REPORT.md"), "Phase 0 - Audit",
                          [("Per-experiment audit", "\n".join(lines)),
                           ("Old vs corrected", old_vs_new)])
    man.write()
    print(f"[phase0] wrote {man.dir}")
    return man.dir
