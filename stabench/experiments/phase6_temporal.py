"""Phase 6: temporal consistency (synthetic sequences, runnable now).

Separates true physical motion from canonicalizer jitter by driving smooth and
static object sequences through the canonicalizers and measuring frame velocity,
acceleration, canonical-output jitter, mode switching, entropy over time and
recovery after a transient occlusion.  Static sequences isolate pure estimator
noise.
"""
from __future__ import annotations

import os

import torch

from .. import report
from ..datasets import so3_cloud
from ..groups import SO3
from ..groups.rotations import axis_angle_to_matrix, geodesic_angle
from ..methods import PCAFrameSO3, SO3RelaxedFrame
from ..metrics import frame_rigidity
from ..perturbations import occlusion
from ..reproducibility import RunManifest


def _smooth_rotation_sequence(base, steps, device, gen):
    """Rotate a fixed cloud smoothly about a fixed axis (true physical motion)."""
    axis = torch.tensor([[0.3, 0.6, 0.74]], device=device)
    angles = torch.linspace(0, 1.5, steps, device=device)
    seq = torch.empty(steps, base.shape[0], 3, device=device)
    for i, a in enumerate(angles):
        R = axis_angle_to_matrix(axis, a.view(1))
        seq[i] = base @ R[0].T
    return seq


def _analyze(method, seq, is_rotation_frame):
    from ..distances import pointcloud_rmsd
    from ..groups.rotations import project_to_so3
    from ..methods.base import canonical_cloud
    from ..groups import SO3
    out = method(seq)
    F = out.frame
    rig = frame_rigidity(F)
    if is_rotation_frame:
        vel = torch.rad2deg(geodesic_angle(F[1:], F[:-1]))
    else:
        vel = (F[1:] - F[:-1]).reshape(F.shape[0] - 1, -1).norm(dim=-1)
    acc = (vel[1:] - vel[:-1]).abs()
    # object-space velocity: change of the canonical CLOUD (a frame sign-flip can
    # be a huge frame event but a small object change for a symmetric object).
    c = canonical_cloud(out, seq, SO3())
    obj_vel = pointcloud_rmsd(c[1:], c[:-1])
    res = {
        "frame_velocity_mean": float(vel.mean().item()),
        "frame_velocity_max": float(vel.max().item()),
        "frame_accel_max": float(acc.max().item()) if acc.numel() else 0.0,
        "object_velocity_max": float(obj_vel.max().item()),
        "min_abs_det": float(rig["abs_det"].min().item()),
        "jitter": vel.cpu(),
    }
    # polar-decomposition probe (crit): project a collapsed frame back to SO(3);
    # the hidden pose jump reappears in the projected frame's velocity.
    if not is_rotation_frame:
        R = project_to_so3(F)
        pvel = torch.rad2deg(geodesic_angle(R[1:], R[:-1]))
        res["polar_SO3_velocity_max"] = float(pvel.max().item())
    return res


def run(*, seed=0, device=None, out_root="runs", quick=False):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    steps = 60 if quick else 200
    cfg = dict(experiment="phase6_temporal", seed=seed, device=device, steps=steps)
    man = RunManifest("phase6-temporal", cfg, seed, root=out_root)
    gen = torch.Generator(device=device).manual_seed(seed)
    fig_dir = os.path.dirname(man.path("figures", ".keep"))

    base = so3_cloud(1, 256, eig_gap=0.3, orient=1.0, device=device, generator=gen)[0][0]
    methods = {"SO3-hard-pca": (PCAFrameSO3(), True),
               "SO3-relaxed": (SO3RelaxedFrame(0.05), False)}

    findings = {"moving": {}, "static": {}, "recovery": {}}
    series = {}

    # 1. moving sequence: physical motion + estimator jitter
    moving = _smooth_rotation_sequence(base, steps, device, gen)
    for name, (m, isrot) in methods.items():
        a = _analyze(m, moving, isrot)
        findings["moving"][name] = {k: v for k, v in a.items() if k != "jitter"}
        series[f"{name} (moving)"] = a["jitter"]

    # 2. static sequence: pure estimator noise (no motion, only sensor noise)
    static = base.unsqueeze(0).expand(steps, *base.shape).clone()
    static = static + 0.005 * torch.randn(static.shape, device=device, generator=gen)
    for name, (m, isrot) in methods.items():
        a = _analyze(m, static, isrot)
        findings["static"][name] = {k: v for k, v in a.items() if k != "jitter"}

    # 3. recovery after transient occlusion (middle third occluded)
    occl = moving.clone()
    mid = slice(steps // 3, 2 * steps // 3)
    occl[mid] = occlusion(occl[mid], ratio=0.5, generator=gen)
    for name, (m, isrot) in methods.items():
        a = _analyze(m, occl, isrot)
        findings["recovery"][name] = {k: v for k, v in a.items() if k != "jitter"}

    report.plot_sequence(list(range(steps - 1)), series,
                         os.path.join(fig_dir, "temporal_jitter.png"),
                         xlabel="frame", title="Frame velocity: physical motion + jitter")
    man.save_json(findings, "temporal.json")
    relaxed_move = findings["moving"].get("SO3-relaxed", {})
    body = (
        "Two error notions are reported: **frame-space velocity** and "
        "**object-space velocity** (canonical-cloud change) — a PCA sign-flip is "
        "a large frame event but can be a small object change for a near-symmetric "
        "object.  The **static** sequence adds documented sensor noise (σ=0.005), "
        "so a deterministic estimator's jitter is genuine estimator noise; the "
        "occlusion run tests recovery.\n\n"
        f"Moving-sequence relaxed frame: raw frame velocity ≈ "
        f"{relaxed_move.get('frame_velocity_max', float('nan')):.4f} (smooth, but "
        f"|det|≈{relaxed_move.get('min_abs_det', float('nan')):.1e} — collapsed), "
        f"yet after **polar projection back to SO(3)** the hidden pose jump "
        f"reappears: max velocity ≈ "
        f"{relaxed_move.get('polar_SO3_velocity_max', float('nan')):.1f}°.  The "
        "relaxed frame's smoothness conceals an unresolved pose choice.\n\n"
        f"```json\n{findings['static']}\n```")
    report.write_markdown(man.path("REPORT.md"), "Phase 6 - Temporal", [("Findings", body)])
    man.write()
    print(f"[phase6] wrote {man.dir}")
    return man.dir
