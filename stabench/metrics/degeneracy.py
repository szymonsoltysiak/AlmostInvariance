"""Degeneracy scores ``s(x)`` with ``s(x) = 0 <=> x in Sigma`` (Def. 7.1).

These are the surrogate distances to the singular set used to condition all
stability metrics (H3: instability concentrates near the singular set).  The
worked examples of the paper give the canonical choices:

* SO(2): equivariant-moment magnitude ``||m(x)||`` (Sec. 9.1);
* SO(3): covariance eigenvalue gap and orientation-moment magnitude (Sec. 9.2);
* S_n: minimum pairwise score gap (Sec. 9.3).
"""
from __future__ import annotations

import torch


@torch.no_grad()
def so2_moment_score(x: torch.Tensor) -> torch.Tensor:
    """``||m(x)||`` with the weight-1 equivariant moment ``m(x)=sum_i x_i ||x_i||^2``.

    Under ``x_i -> R x_i`` we have ``m -> R m`` (``||x_i||`` is invariant), so
    ``m`` is a genuine SO(2)-equivariant vector and vanishes exactly on the
    symmetric (singular) set.  ``x``: ``(B, N, 2)`` -> ``(B,)``.
    """
    xc = x - x.mean(dim=1, keepdim=True)
    w = (xc ** 2).sum(dim=-1, keepdim=True)      # ||x_i||^2
    m = (xc * w).sum(dim=1)                       # (B, 2)
    return m.norm(dim=-1)


@torch.no_grad()
def so3_eig_gap_score(x: torch.Tensor) -> torch.Tensor:
    """Minimum adjacent eigenvalue gap of the covariance, ``(B,)``.

    Vanishes when two principal axes become degenerate (repeated eigenvalue) --
    the primary SO(3) singular stratum.
    """
    xc = x - x.mean(dim=1, keepdim=True)
    cov = torch.bmm(xc.transpose(1, 2), xc) / x.shape[1]
    e = torch.linalg.eigvalsh(cov)               # ascending, (B, 3)
    gaps = e[:, 1:] - e[:, :-1]
    return gaps.min(dim=-1).values


@torch.no_grad()
def so3_orientation_moment_score(x: torch.Tensor) -> torch.Tensor:
    """Smallest odd (cubic) orientation moment along principal axes, ``(B,)``.

    ``m_k = sum_i (u_k . x_i)^3``; vanishing ``m_k`` is the sign-ambiguity part
    of the SO(3) singular set (Sec. 9.2).
    """
    xc = x - x.mean(dim=1, keepdim=True)
    cov = torch.bmm(xc.transpose(1, 2), xc) / x.shape[1]
    _, U = torch.linalg.eigh(cov)                # columns = eigenvectors, (B,3,3)
    proj = torch.bmm(xc, U)                       # (B, N, 3)
    m = (proj ** 3).mean(dim=1).abs()             # (B, 3)
    return m.min(dim=-1).values


@torch.no_grad()
def sorting_gap_score(scores: torch.Tensor) -> torch.Tensor:
    """Minimum pairwise score gap for permutation/sorting canonicalisation.

    ``scores``: ``(B, n)`` -> ``(B,)``.  Zero on the tie set ``Sigma``.
    """
    srt, _ = torch.sort(scores, dim=-1)
    gaps = srt[:, 1:] - srt[:, :-1]
    return gaps.min(dim=-1).values


# --- scale-normalized degeneracy scores (B.4) ------------------------------
# Dimensionless so curves are comparable across groups/domains.


@torch.no_grad()
def so2_moment_score_normalized(x: torch.Tensor) -> torch.Tensor:
    """``||m(x)|| / (sum_i ||x_i||^3)`` in ``[0, 1]`` -- moment relative to scale."""
    xc = x - x.mean(dim=1, keepdim=True)
    r = xc.norm(dim=-1)                            # (B, N)
    w = (r ** 2)
    m = (xc * w.unsqueeze(-1)).sum(dim=1).norm(dim=-1)
    denom = (r ** 3).sum(dim=1) + 1e-12
    return (m / denom).clamp(0, 1)


@torch.no_grad()
def so3_eig_gap_normalized(x: torch.Tensor) -> torch.Tensor:
    """``(lambda_min-gap) / trace(C)`` -- eigengap relative to covariance scale."""
    xc = x - x.mean(dim=1, keepdim=True)
    cov = torch.bmm(xc.transpose(1, 2), xc) / x.shape[1]
    e = torch.linalg.eigvalsh(cov)
    gap = (e[:, 1:] - e[:, :-1]).min(dim=-1).values
    tr = e.sum(dim=-1) + 1e-12
    return (gap / tr).clamp(0, 1)


@torch.no_grad()
def sorting_gap_normalized(scores: torch.Tensor) -> torch.Tensor:
    """``(s_(1)-s_(2))_min / (s_max - s_min)`` -- min gap relative to score range."""
    srt, _ = torch.sort(scores, dim=-1)
    gap = (srt[:, 1:] - srt[:, :-1]).min(dim=-1).values
    rng = (srt[:, -1] - srt[:, 0]) + 1e-12
    return (gap / rng).clamp(0, 1)


SCORES = {
    "so2_moment": so2_moment_score,
    "so3_eig_gap": so3_eig_gap_score,
    "so3_orientation": so3_orientation_moment_score,
    "sorting_gap": sorting_gap_score,
}

NORMALIZED_SCORES = {
    "so2_moment": so2_moment_score_normalized,
    "so3_eig_gap": so3_eig_gap_normalized,
    "sorting_gap": sorting_gap_normalized,
}


# --- yaw / horizontal-plane degeneracy (plan §4.2, §4.3) -------------------
# Real LiDAR objects live on the ground plane: roll/pitch are fixed by gravity
# and yaw is the canonicalization nuisance.  The relevant singular set is the
# set of horizontally *isotropic* objects, where the leading horizontal
# principal axis is undefined.


@torch.no_grad()
def horizontal_covariance(x: torch.Tensor) -> torch.Tensor:
    """Horizontal (xy) scatter matrix ``C = sum_i (p_i-mean)(p_i-mean)^T``, ``(B,2,2)``.

    Uses the *unnormalized* scatter of the plan's ``C(X) = sum_i ...`` definition;
    all scores built on it are ratios, so the normalization cancels.
    """
    xy = x[..., :2]
    xc = xy - xy.mean(dim=1, keepdim=True)
    return torch.bmm(xc.transpose(1, 2), xc)


@torch.no_grad()
def yaw_eigengap_normalized(x: torch.Tensor) -> torch.Tensor:
    """``s_yaw = (lambda_1 - lambda_2) / (lambda_1 + lambda_2 + eps)`` in ``[0,1]``.

    The primary Waymo/LiDAR degeneracy score (plan §4.2).  Dimensionless, so it
    is comparable across object sizes and sensor ranges -- essential because the
    plan requires controlling for object size and range (§21).  ``s_yaw = 0``
    exactly on the horizontally isotropic (singular) stratum, where the leading
    horizontal axis -- and hence the hard yaw canonicalizer -- is undefined.
    """
    e = torch.linalg.eigvalsh(horizontal_covariance(x))     # ascending, (B,2)
    l2, l1 = e[:, 0], e[:, 1]
    return ((l1 - l2) / (l1 + l2 + 1e-12)).clamp(0, 1)


@torch.no_grad()
def yaw_eigenvalues(x: torch.Tensor) -> torch.Tensor:
    """Horizontal eigenvalues ``(lambda_1 >= lambda_2)``, ``(B,2)`` -- retained raw
    per plan §4.2 ("Also retain: lambda1, lambda2 ...")."""
    e = torch.linalg.eigvalsh(horizontal_covariance(x))
    return torch.stack([e[:, 1], e[:, 0]], dim=-1)


@torch.no_grad()
def yaw_sign_moment_normalized(x: torch.Tensor) -> torch.Tensor:
    """Degeneracy statistic of the 180-degree sign rule itself (plan §4.3).

    The leading horizontal axis is only defined up to sign, so a hard yaw
    canonicalizer must break the tie with a documented rule.  Here the rule is
    the sign of the third moment along that axis; this score is the normalized
    magnitude of that moment, ``|m_3| / (sum_i |proj_i|^3 + eps)``, which
    vanishes exactly where the sign rule is undefined.

    The plan is explicit that "the sign rule itself must also have a degeneracy
    statistic if it can fail" -- so a full account of the singular set for yaw
    canonicalization is ``{s_yaw = 0} union {sign moment = 0}``.
    """
    xy = x[..., :2]
    xc = xy - xy.mean(dim=1, keepdim=True)
    C = torch.bmm(xc.transpose(1, 2), xc)
    _, V = torch.linalg.eigh(C)                  # ascending; last col = leading
    axis = V[:, :, -1]                            # (B,2)
    proj = torch.einsum("bnd,bd->bn", xc, axis)   # (B,N)
    m3 = (proj ** 3).sum(dim=1).abs()
    denom = (proj.abs() ** 3).sum(dim=1) + 1e-12
    return (m3 / denom).clamp(0, 1)


@torch.no_grad()
def yaw_joint_degeneracy(x: torch.Tensor) -> torch.Tensor:
    """``min(s_yaw, sign-moment)`` -- distance to the FULL yaw singular set.

    A hard yaw canonicalizer can tear either by axis exchange (``s_yaw -> 0``) or
    by sign flip (``sign moment -> 0``); the joint score is the distance to
    whichever failure is nearer.  Both components are also retained separately so
    the two mechanisms can be distinguished in the analysis.
    """
    return torch.minimum(yaw_eigengap_normalized(x), yaw_sign_moment_normalized(x))


# --- molecular / 3D PCA degeneracy (plan §12) ------------------------------


@torch.no_grad()
def pca3_gaps(x: torch.Tensor, weights: torch.Tensor | None = None) -> dict:
    """Normalized adjacent eigenvalue gaps of a 3D covariance (plan §12).

    Returns ``s_12 = (l1-l2)/(l1+l2+eps)``, ``s_23 = (l2-l3)/(l2+l3+eps)``, the
    primary score ``s_pca = min(s_12, s_23)``, the raw eigenvalues, and the
    orientation (odd-moment) score used by the PCA sign rule.

    ``weights``: optional per-atom weights ``(B, n)`` -- the plan asks for both
    uniform weights and "a chemically meaningful deterministic weighting"
    (atomic mass is the natural choice, giving the inertia tensor).  All gap
    scores are ratios, so the weight normalization cancels.
    """
    xc = x - (x * weights.unsqueeze(-1)).sum(1, keepdim=True) / weights.sum(1).view(-1, 1, 1) \
        if weights is not None else x - x.mean(dim=1, keepdim=True)
    if weights is not None:
        cov = torch.einsum("bn,bni,bnj->bij", weights, xc, xc)
    else:
        cov = torch.bmm(xc.transpose(1, 2), xc)
    e, V = torch.linalg.eigh(cov)                 # ascending, (B,3)
    l3, l2, l1 = e[:, 0], e[:, 1], e[:, 2]        # l1 >= l2 >= l3
    s12 = ((l1 - l2) / (l1 + l2 + 1e-12)).clamp(0, 1)
    s23 = ((l2 - l3) / (l2 + l3 + 1e-12)).clamp(0, 1)
    # orientation/sign moments along each principal axis, scale-normalized
    proj = torch.bmm(xc, V)                        # (B, n, 3)
    m3 = (proj ** 3).sum(dim=1).abs()
    den = (proj.abs() ** 3).sum(dim=1) + 1e-12
    orient = (m3 / den).clamp(0, 1)                # (B,3)
    return {
        "s_12": s12, "s_23": s23,
        "s_pca": torch.minimum(s12, s23),
        "eigenvalues": torch.stack([l1, l2, l3], dim=-1),
        "orientation_score": orient.min(dim=-1).values,
        "orientation_scores_all": orient,
        # distance to the full PCA singular set: gap OR sign degeneracy
        "s_joint": torch.minimum(torch.minimum(s12, s23), orient.min(dim=-1).values),
    }


@torch.no_grad()
def pca3_s_pca(x: torch.Tensor) -> torch.Tensor:
    """``s_PCA = min(s_12, s_23)`` -- convenience wrapper for ``degeneracy_fn``."""
    return pca3_gaps(x)["s_pca"]


# --- image orientation degeneracy (plan §18) --------------------------------
# A tissue patch has no canonical orientation, so any orientation
# canonicalizer must pick one from image structure.  The structure tensor is
# the standard such statistic, and it is degenerate exactly when the patch is
# locally isotropic -- no dominant direction exists to align to.


@torch.no_grad()
def structure_tensor(img: torch.Tensor) -> torch.Tensor:
    """Image structure tensor, summed over pixels. ``(B,C,H,W)`` -> ``(B,2,2)``.

    ``J = sum_pixels [[Ix^2, IxIy], [IxIy, Iy^2]]`` on the channel-averaged
    image.  Its eigenvectors give the dominant local orientation and its
    eigenvalues say how dominant that orientation is.
    """
    g = img.mean(dim=1) if img.dim() == 4 else img            # (B,H,W)
    # central differences; interior only, so the border does not fabricate edges
    ix = (g[:, 1:-1, 2:] - g[:, 1:-1, :-2]) * 0.5
    iy = (g[:, 2:, 1:-1] - g[:, :-2, 1:-1]) * 0.5
    jxx = (ix * ix).sum(dim=(1, 2))
    jyy = (iy * iy).sum(dim=(1, 2))
    jxy = (ix * iy).sum(dim=(1, 2))
    return torch.stack([torch.stack([jxx, jxy], -1),
                        torch.stack([jxy, jyy], -1)], dim=-2)


@torch.no_grad()
def image_orientation_score(img: torch.Tensor) -> torch.Tensor:
    """``s(I) = (lambda_1-lambda_2)/(lambda_1+lambda_2+eps)`` in ``[0,1]`` (§18).

    This is *coherence*: 1 for a patch with one strong direction, 0 for an
    isotropic patch where the dominant orientation -- and hence any orientation
    canonicalizer -- is undefined.  Dimensionless, so it does not merely track
    patch contrast or brightness, which matters because both vary widely across
    stained tissue.
    """
    e = torch.linalg.eigvalsh(structure_tensor(img))          # ascending (B,2)
    l2, l1 = e[:, 0], e[:, 1]
    return ((l1 - l2) / (l1 + l2 + 1e-12)).clamp(0, 1)


@torch.no_grad()
def image_orientation_angle(img: torch.Tensor) -> torch.Tensor:
    """Dominant orientation of the structure tensor, in ``(-pi/2, pi/2]``.

    Defined only modulo ``pi`` (a direction, not a vector), which is itself part
    of the singular structure: an orientation canonicalizer built on it inherits
    that ambiguity on top of the isotropy degeneracy.
    """
    J = structure_tensor(img)
    _, V = torch.linalg.eigh(J)
    axis = V[:, :, -1]
    return torch.atan2(axis[:, 1], axis[:, 0])
