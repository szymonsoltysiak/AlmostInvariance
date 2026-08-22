"""Pose/selector-space stability, separate from object-space stability (plan §3).

Why this module exists
----------------------
The real-data experiments showed that **object-space sensitivity can stay small
while the canonical pose flips discontinuously**.  The reason is structural: near
a symmetry the two configurations the selector chooses between are nearly
identical, so exchanging them barely moves the canonicalized object even though
the selector has jumped by half a turn.  This was observed independently on the
Waymo sign channel, on PCam C4 gaps, and on JetClass sorting ties.

Object-space sensitivity is therefore not a sufficient stability metric for a
canonicalization method, and the three notions are kept strictly separate:

* **object-space**    -- change in the canonicalized object;
* **pose/selector**   -- change in the chosen group element;
* **downstream**      -- change in the model's prediction.

Nothing here collapses them into one number.

A note on quotienting
---------------------
Where a stabiliser is known, the pose distance may be taken in the quotient
``G/H_x``.  That must be done deliberately: quotienting by the *sign* ambiguity
of a yaw selector would divide out exactly the tear under investigation.  Both
the raw selector value and the quotiented one are therefore returned, and the
caller chooses which is appropriate.
"""
from __future__ import annotations

import numpy as np
import torch

from ..groups.rotations import geodesic_angle, project_to_so3, wrap_angle


# --------------------------------------------------------------------------
# pose distances
# --------------------------------------------------------------------------

def yaw_distance(a: torch.Tensor, b: torch.Tensor, quotient: int = 1) -> torch.Tensor:
    """Circular distance between yaw angles, in radians.

    ``quotient=1`` gives the plain circle distance on ``SO(2)`` -- the honest
    choice when investigating a 180-degree sign tear, since it *keeps* the tear
    visible.  ``quotient=2`` divides out the half-turn (distance on ``SO(2)/C_2``),
    which is appropriate only when the object genuinely has that symmetry and the
    question is about something else.
    """
    d = wrap_angle((a - b) * quotient).abs() / quotient
    return d


def so3_distance(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Geodesic angle between rotation matrices, in radians."""
    return geodesic_angle(A, B)


def permutation_distance(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Fraction of positions at which two orderings disagree (Hamming/n)."""
    return (p != q).float().mean(dim=-1)


def discrete_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """0/1 distance for a discrete selector index (e.g. which of K poses)."""
    return (a != b).float()


# --------------------------------------------------------------------------
# fixed-radius pose sensitivity
# --------------------------------------------------------------------------

@torch.no_grad()
def pose_sensitivity(method, x: torch.Tensor, pose_distance, r: float = 0.2,
                     restarts: int = 16, generator=None,
                     pose_of=None, eps_num: float = 1e-12) -> dict:
    """Empirical fixed-radius pose sensitivity (plan §3.1).

    ``max_{|delta|<=r} d_G(a(x+delta), a(x)) / max(r, eps_num)`` estimated over
    ``restarts`` random perturbations of norm exactly ``r``.

    ``pose_of(output) -> tensor`` extracts the selector from a
    :class:`~stabench.output.CanonOutput`; it defaults to ``output.pose``.  A
    method with no pose field returns ``None`` rather than a fabricated value --
    a probability frame does not *have* a single pose, and inventing one would
    misrepresent it (see :func:`distribution_stability`).

    Returns the per-example worst ratio plus the raw pose values, so the caller
    can inspect the actual selector trajectory rather than only its variation.
    """
    getp = pose_of or (lambda o: o.pose)
    out0 = method(x)
    p0 = getp(out0)
    if p0 is None:
        return None
    B = x.shape[0]
    worst = torch.zeros(B, device=x.device)
    argworst = torch.zeros(B, device=x.device)
    denom = max(r, eps_num)
    for _ in range(restarts):
        noise = torch.randn(x.shape, device=x.device, dtype=x.dtype,
                            generator=generator)
        flat = noise.reshape(B, -1)
        delta = (flat / (flat.norm(dim=1, keepdim=True) + 1e-12) * r).reshape_as(x)
        p1 = getp(method(x + delta))
        d = pose_distance(p1, p0)
        d = torch.nan_to_num(d.reshape(B))
        newly = d > worst * denom
        argworst = torch.where(newly, d, argworst)
        worst = torch.maximum(worst, d / denom)
    return {"per_example": worst, "max_pose_change": argworst,
            "pose_reference": p0, "radius": r, "restarts": restarts,
            "kind": "pose_local_fixed_radius"}


@torch.no_grad()
def yaw_pose_sensitivity(method, x, r=0.2, restarts=16, generator=None,
                         quotient=1, in_degrees=True) -> dict:
    """Pose sensitivity for a yaw selector, in degrees per unit input norm.

    ``quotient=1`` keeps the 180-degree sign ambiguity visible; both conventions
    are worth reporting, since their difference *is* the sign tear.
    """
    res = pose_sensitivity(method, x, lambda a, b: yaw_distance(a, b, quotient),
                           r=r, restarts=restarts, generator=generator)
    if res is None:
        return None
    if in_degrees:
        res["per_example"] = torch.rad2deg(res["per_example"])
        res["max_pose_change"] = torch.rad2deg(res["max_pose_change"])
        res["units"] = "degrees per unit input norm"
    res["quotient"] = quotient
    return res


# --------------------------------------------------------------------------
# relaxed frames: raw frame vs projected rigid pose (plan §3.3)
# --------------------------------------------------------------------------

def frame_yaw_angle(frame: torch.Tensor) -> torch.Tensor:
    """Recover the yaw encoded in a (possibly collapsed) 3x3 frame's xy block.

    A relaxed frame that has shrunk toward zero still *points* somewhere; the
    direction survives the collapse even as the magnitude vanishes.  Reading it
    out is the polar-projection probe: it asks whether the frame's continuity
    came from resolving the pose or merely from scaling it away.
    """
    blk = frame[:, :2, :2]
    return -torch.atan2(blk[:, 1, 0], blk[:, 0, 0])


@torch.no_grad()
def projected_pose_sensitivity(method, x, r=0.2, restarts=16, generator=None,
                               in_degrees=True) -> dict:
    """Sensitivity of the **rigid pose recovered from** a relaxed frame (§3.3).

    Reports the projected-pose sensitivity together with the rigidity of the
    frame it came from, because the two must be read jointly: a frame whose
    ``sigma_min`` has collapsed to zero is not a pose estimate at all, and a
    small raw-frame sensitivity obtained that way is not stability.
    """
    from .rigidity import frame_rigidity
    out0 = method(x)
    if out0.frame is None or out0.frame.shape[-1] != out0.frame.shape[-2]:
        return None
    B = x.shape[0]
    a0 = frame_yaw_angle(out0.frame)
    rig0 = frame_rigidity(out0.frame)
    worst_raw = torch.zeros(B, device=x.device)
    worst_pose = torch.zeros(B, device=x.device)
    worst_angle = torch.zeros(B, device=x.device)   # raw angle, not a rate
    denom = max(r, 1e-12)
    for _ in range(restarts):
        noise = torch.randn(x.shape, device=x.device, dtype=x.dtype,
                            generator=generator)
        flat = noise.reshape(B, -1)
        delta = (flat / (flat.norm(dim=1, keepdim=True) + 1e-12) * r).reshape_as(x)
        o1 = method(x + delta)
        worst_raw = torch.maximum(
            worst_raw, (o1.frame - out0.frame).reshape(B, -1).norm(dim=1) / denom)
        d = torch.nan_to_num(yaw_distance(frame_yaw_angle(o1.frame), a0))
        worst_angle = torch.maximum(worst_angle, d)
        worst_pose = torch.maximum(worst_pose, d / denom)
    if in_degrees:
        worst_pose = torch.rad2deg(worst_pose)
        worst_angle = torch.rad2deg(worst_angle)
    return {"raw_frame_sensitivity": worst_raw,
            "projected_pose_sensitivity": worst_pose,
            # the raw angular change, which unlike the sensitivity RATE is
            # bounded by 180 degrees; conflating the two produced a nonsensical
            # "900 degree" figure in an earlier version
            "max_pose_change_deg": worst_angle,
            "sigma_min": rig0["sigma_min"], "sigma_max": rig0["sigma_max"],
            "abs_det": rig0["abs_det"],
            "orthogonality_defect": rig0["orthogonality_defect"],
            "radius": r, "restarts": restarts,
            "note": ("raw-frame continuity obtained while sigma_min -> 0 is "
                     "collapse, not pose stability; read the two together")}


# --------------------------------------------------------------------------
# finite / probability frames (plan §3.4)
# --------------------------------------------------------------------------

@torch.no_grad()
def distribution_stability(method, x, group, r=0.2, restarts=8,
                           generator=None) -> dict:
    """Stability of a pose *distribution* under input perturbation (§3.4).

    A probability frame is not a pose, so no MAP pose is forced here.  Reported:
    change in entropy, in effective support, in the maximum weight, in the
    minimum non-negligible mode mass, and the movement of the highest-weight
    mode.  The MAP mode's movement is labelled a *diagnostic* rather than the
    representation's stability.
    """
    from .probframe import effective_support, pose_entropy
    from ..methods.base import samples_weights
    sw = samples_weights(method(x))
    if sw is None:
        return None
    s0, w0 = sw
    B = w0.shape[0]
    e0 = pose_entropy(w0)
    supp0 = effective_support(w0)
    top0 = w0.argmax(dim=-1)
    d_ent = torch.zeros(B, device=x.device)
    d_supp = torch.zeros(B, device=x.device)
    d_maxw = torch.zeros(B, device=x.device)
    map_moved = torch.zeros(B, device=x.device)
    for _ in range(restarts):
        noise = torch.randn(x.shape, device=x.device, dtype=x.dtype,
                            generator=generator)
        flat = noise.reshape(B, -1)
        delta = (flat / (flat.norm(dim=1, keepdim=True) + 1e-12) * r).reshape_as(x)
        sw1 = samples_weights(method(x + delta))
        if sw1 is None:
            continue
        s1, w1 = sw1
        d_ent = torch.maximum(d_ent, (pose_entropy(w1) - e0).abs())
        d_supp = torch.maximum(d_supp, (effective_support(w1) - supp0).abs())
        d_maxw = torch.maximum(
            d_maxw, (w1.max(dim=-1).values - w0.max(dim=-1).values).abs())
        map_moved = torch.maximum(
            map_moved, (w1.argmax(dim=-1) != top0).float())
    return {"entropy_change": d_ent, "support_change": d_supp,
            "max_weight_change": d_maxw,
            "map_pose_switch_rate": map_moved,
            "entropy": e0, "effective_support": supp0,
            "min_significant_mode_mass": _min_mode_mass(w0),
            "radius": r, "restarts": restarts,
            "note": ("map_pose_switch_rate is a MAP-pose DIAGNOSTIC, not the "
                     "stability of the representation: a probability frame "
                     "represents ambiguity rather than selecting a pose")}


@torch.no_grad()
def _min_mode_mass(w: torch.Tensor, rel_thresh: float = 0.1) -> torch.Tensor:
    """Smallest weight among the significant modes (>rel_thresh x max)."""
    wn = w / w.sum(dim=-1, keepdim=True)
    thr = rel_thresh * wn.max(dim=-1, keepdim=True).values
    masked = torch.where(wn >= thr, wn, torch.full_like(wn, float("inf")))
    return masked.min(dim=-1).values


# --------------------------------------------------------------------------
# temporal pose increments (plan §3.2)
# --------------------------------------------------------------------------

def temporal_pose_increments(poses: torch.Tensor, pose_distance) -> torch.Tensor:
    """``d_G(a(X_t), a(X_{t+1}))`` along a chronological sequence."""
    return pose_distance(poses[1:], poses[:-1])


def jump_rates(increments, thresholds=(30.0, 60.0, 90.0, 150.0)) -> dict:
    """Exceedance rates plus the counts they come from."""
    v = np.asarray(increments, dtype=float)
    v = v[np.isfinite(v)]
    return {f">{t}": {"rate": float((v > t).mean()) if v.size else float("nan"),
                      "n_events": int((v > t).sum()), "n": int(v.size)}
            for t in thresholds}
