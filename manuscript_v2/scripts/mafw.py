"""Margin-adaptive weighted frames (MAWF): primitives for the v3 GPU validation.

Everything the stage scripts share lives here:

* weight primitives  -- hard, uniform, softmax, translation-stabilised sparsemax,
  factored C^2 compact-support pairwise-margin weights (INSTRUCTIONS §3.2);
* threshold calibration to a target E[N_eval] (validation split only);
* the C4 orbit of an image batch and the unnormalised polynomial orientation
  score s_k(x) (computed in float64 so the selector is not decided by fp32 noise);
* the three execution strategies of INSTRUCTIONS §3.3;
* an exactly C4-orbit-invariant hash for the randomized-allocation control.

Convention.  For an image x and quarter turn k, ``rot(x, k) = torch.rot90(x, k,
dims=(-2, -1))`` and ``s_k(x) = score(rot(x, k))``.  Then s_k(rot(x, j)) =
s_{k+j}(x), and the weighted frame prediction

    h_w(x) = sum_k w_k(s(x)) phi(rot(x, k))

is exactly C4-invariant whenever w is permutation-equivariant in the scores.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from typing import Callable

import numpy as np
import torch

# ----------------------------------------------------------------------------
# weight primitives
# ----------------------------------------------------------------------------


def project_simplex(v: torch.Tensor) -> torch.Tensor:
    """Euclidean projection onto the probability simplex along the last dim."""
    q = v.shape[-1]
    u, _ = torch.sort(v, dim=-1, descending=True)
    cssv = torch.cumsum(u, dim=-1) - 1.0
    ind = torch.arange(1, q + 1, device=v.device, dtype=v.dtype)
    cond = u - cssv / ind > 0
    rho = cond.sum(dim=-1, keepdim=True)
    theta = torch.gather(cssv, -1, rho - 1) / rho.to(v.dtype)
    return torch.clamp(v - theta, min=0.0)


def _upcast(s: torch.Tensor) -> torch.Tensor:
    return s.float() if s.dtype in (torch.float16, torch.bfloat16) else s


def sparsemax_weights(scores: torch.Tensor, t: float) -> torch.Tensor:
    """Translation-stabilised sparsemax (exact zeros outside the active support)."""
    s = _upcast(scores)
    s_shifted = s - s.amax(dim=-1, keepdim=True)
    return project_simplex(s_shifted / t)


def smooth_compact_weights(scores: torch.Tensor, t: float) -> torch.Tensor:
    """Factored C^2 compact-support pairwise-margin weights.

    b(u) = (1-u)^3 (1 + 3u + 6u^2) = 1 - u^3 (10 - 15u + 6u^2), u = clip((s_j-s_i)/t, 0, 1).
    w_g == 0.0 exactly iff s_(1) - s_g >= t.
    """
    s = _upcast(scores)
    diff = (s.unsqueeze(-2) - s.unsqueeze(-1)) / t     # diff[..., i, j] = (s_j - s_i)/t
    u = diff.clamp(0.0, 1.0)
    b = (1.0 - u).pow(3) * (1.0 + 3.0 * u + 6.0 * u.square())
    a = b.prod(dim=-1)
    return a / a.sum(dim=-1, keepdim=True)


def softmax_weights(scores: torch.Tensor, tau: float) -> torch.Tensor:
    s = _upcast(scores)
    return torch.softmax((s - s.amax(dim=-1, keepdim=True)) / tau, dim=-1)


def hard_weights(scores: torch.Tensor) -> torch.Tensor:
    """One-hot argmax (ties -> lowest index; not invariant on the measure-zero tie set)."""
    s = _upcast(scores)
    return torch.nn.functional.one_hot(s.argmax(dim=-1), s.shape[-1]).to(s.dtype)


def uniform_weights(scores: torch.Tensor) -> torch.Tensor:
    s = _upcast(scores)
    return torch.full_like(s, 1.0 / s.shape[-1])


def zero_fade_factor(scores: torch.Tensor, t: float) -> torch.Tensor:
    """clip(g/t - 1, 0, 1) with g = s_(1) - s_(2): 0 on the collar g<=t, 1 for g>=2t."""
    g = margin(scores)
    return (g / t - 1.0).clamp(0.0, 1.0)


def margin(scores: torch.Tensor) -> torch.Tensor:
    top2 = torch.topk(_upcast(scores), 2, dim=-1).values
    return top2[..., 0] - top2[..., 1]


def ordered_gaps(scores: torch.Tensor) -> torch.Tensor:
    """(..., q-1) gaps s_(1) - s_(j), j = 2..q."""
    srt = torch.sort(_upcast(scores), dim=-1, descending=True).values
    return srt[..., :1] - srt[..., 1:]


def weights_for(kind: str, scores: torch.Tensor, t: float | None = None) -> torch.Tensor:
    if kind == "sparsemax":
        return sparsemax_weights(scores, t)
    if kind == "smooth":
        return smooth_compact_weights(scores, t)
    if kind == "softmax":
        return softmax_weights(scores, t)
    if kind == "hard":
        return hard_weights(scores)
    if kind == "uniform":
        return uniform_weights(scores)
    raise ValueError(kind)


def n_eval(w: torch.Tensor) -> torch.Tensor:
    return (w > 0).sum(dim=-1)


# ----------------------------------------------------------------------------
# calibration
# ----------------------------------------------------------------------------


def mean_n_eval(kind: str, scores: torch.Tensor, t: float) -> float:
    if kind == "smooth":                       # exact identity, no weights needed
        return 1.0 + float((ordered_gaps(scores) < t).double().sum(-1).mean())
    return float(n_eval(weights_for(kind, scores, t)).double().mean())


def calibrate_threshold(kind: str, scores: torch.Tensor, target: float,
                        iters: int = 200) -> dict:
    """Bisection (in log t) for the t whose mean N_eval on ``scores`` hits ``target``.

    N_eval(t) is a nondecreasing step function, so an exact hit is generally
    impossible; we return the smallest t with mean N >= target (within the
    bisection tolerance) and report the achieved value.
    """
    scores = scores.double()
    rng = float((scores.amax(-1) - scores.amin(-1)).max())
    lo, hi = 1e-14, max(rng, 1e-12) * 4.0
    if mean_n_eval(kind, scores, hi) < target:
        raise ValueError(f"target {target} unreachable for {kind}")
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        if mean_n_eval(kind, scores, mid) >= target:
            hi = mid
        else:
            lo = mid
        if hi / lo < 1 + 1e-12:
            break
    return {"kind": kind, "target": target, "t": hi,
            "achieved": mean_n_eval(kind, scores, hi)}


# ----------------------------------------------------------------------------
# C4 image orbit and polynomial orientation score
# ----------------------------------------------------------------------------

C_PCAM = 11.0 / (2.0 * math.sqrt(3.0 * 94 * 94))   # = 0.03378 (prop:calibrated-scores)


def rot(x: torch.Tensor, k: int) -> torch.Tensor:
    return torch.rot90(x, k, dims=(-2, -1))


def c4_orbit(x: torch.Tensor) -> torch.Tensor:
    """(B,C,H,W) -> (B,4,C,H,W), orbit[:, k] = rot(x, k)."""
    return torch.stack([rot(x, k) for k in range(4)], dim=1)


def c4_scores(img: torch.Tensor) -> torch.Tensor:
    """Unnormalised polynomial orientation score, float64, (B,4).

    s_k(x) = mean (D_x u_k)^2 - mean (D_y u_k)^2 + mean (D_x u_k)^3,  u_k = gray(rot(x,k)).
    Never divided by range(s).  Differentiable (used by the tie-directed attack).
    """
    g = img.double().mean(dim=1)
    out = []
    for q in range(4):
        r = torch.rot90(g, q, dims=(-2, -1))
        dx = r[:, 1:-1, 2:] - r[:, 1:-1, :-2]
        dy = r[:, 2:, 1:-1] - r[:, :-2, 1:-1]
        out.append((dx ** 2).mean(dim=(1, 2)) - (dy ** 2).mean(dim=(1, 2))
                   + (dx ** 3).mean(dim=(1, 2)))
    return torch.stack(out, dim=-1)


# ----------------------------------------------------------------------------
# three execution strategies (INSTRUCTIONS §3.3)
# ----------------------------------------------------------------------------


def dense_weighted_forward(encoder: Callable, x_orbit: torch.Tensor,
                           w: torch.Tensor) -> torch.Tensor:
    """Static (B*q) batch through the encoder; weighted sum over the orbit."""
    B, q = x_orbit.shape[:2]
    out = encoder(x_orbit.reshape(B * q, *x_orbit.shape[2:])).reshape(B, q, -1)
    return (w.to(out.dtype).unsqueeze(-1) * out).sum(1)


def dynamic_sparse_forward(encoder: Callable, x_orbit: torch.Tensor,
                           w: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
    """Gather only active frames (data-dependent shape => one device->host sync).

    ``deterministic=False`` accumulates with ``index_add_`` (atomic, possibly
    nondeterministic in fp32).  ``deterministic=True`` scatters into a zero
    (B,q,D) buffer and reduces over q in the same order as the dense strategy,
    which makes it bit-comparable to ``dense_weighted_forward``.
    """
    B, q = x_orbit.shape[:2]
    mask = w > 0
    out_a = encoder(x_orbit[mask])
    wa = w[mask].to(out_a.dtype).unsqueeze(-1)
    if deterministic:
        buf = out_a.new_zeros(B, q, out_a.shape[-1])
        buf[mask] = wa * out_a
        return buf.sum(1)
    b_idx = mask.nonzero(as_tuple=True)[0]
    res = out_a.new_zeros(B, out_a.shape[-1])
    return res.index_add_(0, b_idx, wa * out_a)


def bucketed_sparse_forward(encoder: Callable, x_orbit: torch.Tensor,
                            w: torch.Tensor) -> torch.Tensor:
    """Support bucketing: one contiguous top-1 batch for |A|=1, dense on the rest."""
    B, q = x_orbit.shape[:2]
    mask = w > 0
    k = mask.sum(-1)
    one = k == 1
    if B == 1:                                       # slice directly
        if bool(one[0]):
            j = int(w[0].argmax())
            return encoder(x_orbit[:, j])
        return dense_weighted_forward(encoder, x_orbit[:, mask[0]], w[:, mask[0]])
    top = w.argmax(-1)
    idx1 = one.nonzero(as_tuple=True)[0]
    idxm = (~one).nonzero(as_tuple=True)[0]
    parts, order = [], []
    if idx1.numel():
        parts.append(encoder(x_orbit[idx1, top[idx1]]))
        order.append(idx1)
    if idxm.numel():
        parts.append(dense_weighted_forward(encoder, x_orbit[idxm], w[idxm]))
        order.append(idxm)
    outs = torch.cat(parts, 0)
    res = outs.new_empty(B, outs.shape[-1])
    res[torch.cat(order)] = outs
    return res


STRATEGIES = {"dense": dense_weighted_forward,
              "dynamic": dynamic_sparse_forward,
              "bucketed": bucketed_sparse_forward}


# ----------------------------------------------------------------------------
# orbit-invariant hash (randomized-allocation control)
# ----------------------------------------------------------------------------


def orbit_hash_uniform(img_hwc_uint8: np.ndarray, salt: bytes = b"") -> float:
    """u(Gx) in [0,1): SHA-256 of the lexicographically smallest C4 rotation.

    Exactly C4-invariant: the set {rot^k x} is identical for every element of the
    orbit, so its lexicographic minimum (and hence the hash) is too.  Uses the
    original uint8 pixels, so no rounding is needed.
    """
    a = np.ascontiguousarray(img_hwc_uint8)
    cands = [np.ascontiguousarray(np.rot90(a, k, axes=(0, 1))).tobytes() for k in range(4)]
    h = hashlib.sha256(salt + min(cands)).digest()
    return int.from_bytes(h[:8], "big") / 2.0 ** 64


def orbit_hash_batch(x_uint8_nhwc: np.ndarray, salt: bytes = b"") -> np.ndarray:
    return np.array([orbit_hash_uniform(x, salt) for x in x_uint8_nhwc])


def random_allocation_weights(scores: torch.Tensor, u: torch.Tensor, p: float) -> torch.Tensor:
    """Uniform 4-pass where u(Gx) < p, hard top-1 otherwise (margin-blind)."""
    w = hard_weights(scores)
    sel = (u < p).unsqueeze(-1)
    return torch.where(sel, uniform_weights(scores), w)


def histogram_allocation_weights(scores: torch.Tensor, u: torch.Tensor, u2: torch.Tensor,
                                 hist: list[float]) -> torch.Tensor:
    """Match an empirical support-size histogram P(|A|=k), k=1..q, margin-blindly.

    A sample whose orbit hash falls in the k-th interval gets uniform weights on
    the hard top-1 frame plus k-1 further frames chosen by a second orbit hash
    u2 (offsets relative to the equivariant top-1 frame, so the output stays
    exactly invariant).
    """
    q = scores.shape[-1]
    cum = np.cumsum([0.0] + list(hist))
    cum[-1] = 1.0 + 1e-12
    kk = torch.as_tensor(np.searchsorted(cum, u.cpu().numpy(), side="right"),
                         device=scores.device).clamp(1, q)
    top = hard_weights(scores).argmax(-1)
    perms = list(__import__("itertools").permutations(range(1, q)))
    pi = (u2 * len(perms)).long().clamp(max=len(perms) - 1)
    w = torch.zeros_like(_upcast(scores))
    ar = torch.arange(scores.shape[0], device=scores.device)
    w[ar, top] = 1.0
    perm_t = torch.tensor(perms, device=scores.device)       # (P, q-1)
    for j in range(q - 1):
        add = kk > (j + 1)
        off = perm_t[pi, j]
        w[ar[add], (top[add] + off[add]) % q] = 1.0
    return w / w.sum(-1, keepdim=True)


# ----------------------------------------------------------------------------
# reproducibility helpers
# ----------------------------------------------------------------------------


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=os.path.dirname(__file__)).decode().strip()
    except Exception:
        return "unknown"


def git_dirty() -> bool:
    try:
        out = subprocess.check_output(["git", "status", "--porcelain"],
                                      cwd=os.path.dirname(__file__)).decode()
        return bool(out.strip())
    except Exception:
        return True


def state_hash(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def array_hash(a) -> str:
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def hardware_info() -> dict:
    d = {"torch": torch.__version__, "cuda": torch.version.cuda}
    if torch.cuda.is_available():
        d["gpu"] = torch.cuda.get_device_name()
        try:
            d["nvidia_smi"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                 "--format=csv,noheader"]).decode().strip()
        except Exception:
            pass
    return d


class NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, torch.Tensor):
            return o.tolist()
        return super().default(o)


def dump_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "w") as f:
        json.dump(obj, f, indent=1, cls=NpEncoder)
    os.replace(path + ".part", path)


def auroc(prob: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import rankdata
    r = rankdata(prob)
    npos, nneg = int((y == 1).sum()), int((y == 0).sum())
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
