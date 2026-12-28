"""Stage A: Gate G0 (symmetry, exact support, conventions) and Gate G2 equivalence.

Writes manuscript_v2/logs/stage_a_gates.json and exits non-zero if any gate fails.
Latency profiling is in stage_a_latency.py (it needs PCam scores).
"""
from __future__ import annotations

import itertools
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import mafw  # noqa: E402
from models_v3 import SmallCNNv3, InvariantSpectrumNet  # noqa: E402

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEV = "cuda" if torch.cuda.is_available() else "cpu"
TOL = {torch.float32: 1e-5, torch.float64: 1e-11}
RESULTS: dict = {"checks": {}}
FAILED: list[str] = []


def record(name, ok, **info):
    RESULTS["checks"][name] = {"pass": bool(ok), **info}
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info if info else ''}", flush=True)
    if not ok:
        FAILED.append(name)


# ---------------------------------------------------------------------------
# G0.1 weight invariants on random / tie / boundary score vectors
# ---------------------------------------------------------------------------

def score_cases(dtype, t):
    g = torch.Generator().manual_seed(0)
    cases = {"random": torch.randn(4096, 4, generator=g, dtype=dtype) * t * 2}
    base = torch.randn(512, 4, generator=g, dtype=dtype)
    two = base.clone(); two[:, 1] = two[:, 0]; two[:, 2:] = two[:, :1] - 3 * t
    cases["tie2"] = two
    three = base.clone(); three[:, 1] = three[:, 0]; three[:, 2] = three[:, 0]
    three[:, 3] = three[:, 0] - 0.5 * t
    cases["tie3"] = three
    cases["tie_all"] = base[:, :1].repeat(1, 4)
    for name, d in (("boundary_minus", t - 1e-5), ("boundary_exact", t),
                    ("boundary_plus", t + 1e-5)):
        s = torch.zeros(512, 4, dtype=dtype)
        s[:, 0] = 0.5
        s[:, 1] = 0.5 - torch.tensor(d, dtype=dtype)
        s[:, 2:] = 0.5 - 3 * t
        # randomise positions (weights must be permutation equivariant)
        perm = torch.stack([torch.randperm(4, generator=g) for _ in range(512)])
        cases[name] = torch.gather(s, 1, perm)
    return cases


def check_weights():
    for dtype in (torch.float32, torch.float64):
        for t in (0.25, 0.1, 1e-3):            # 0.25 is a dyadic -> exact boundary in fp
            for cname, s in score_cases(dtype, t).items():
                ws = mafw.sparsemax_weights(s, t)
                wm = mafw.smooth_compact_weights(s, t)
                in_margin = (s.amax(-1, keepdim=True) - s) < t
                for kind, w in (("sparsemax", ws), ("smooth", wm)):
                    ok = bool((w >= 0).all()) and float((w.sum(-1) - 1).abs().max()) < 1e-6 \
                        and bool((w[~in_margin] == 0.0).all())
                    tag = f"G0.weights/{kind}/{str(dtype)[6:]}/t={t}/{cname}"
                    record(tag, ok, max_sum_err=float((w.sum(-1) - 1).abs().max()),
                           nonzero_outside=int((w[~in_margin] != 0).sum()))
                sub = bool(((ws > 0) <= (wm > 0)).all())
                record(f"G0.support_subset/{str(dtype)[6:]}/t={t}/{cname}", sub)
                # smooth support is EXACTLY the margin set
                record(f"G0.smooth_support_exact/{str(dtype)[6:]}/t={t}/{cname}",
                       bool(((wm > 0) == in_margin).all()))
                # permutation equivariance (exact)
                perm = torch.randperm(4)
                for kind, fn in (("sparsemax", mafw.sparsemax_weights),
                                 ("smooth", mafw.smooth_compact_weights)):
                    d = float((fn(s[:, perm], t) - fn(s, t)[:, perm]).abs().max())
                    record(f"G0.perm_equivariance/{kind}/{str(dtype)[6:]}/t={t}/{cname}",
                           d < TOL[dtype], max_abs=d)
    # documented example s = (1, .95, .92, .91), t = .1
    s = torch.tensor([[1.0, 0.95, 0.92, 0.91]], dtype=torch.float64)
    na = int(mafw.n_eval(mafw.sparsemax_weights(s, 0.1)))
    nm = int(mafw.n_eval(mafw.smooth_compact_weights(s, 0.1)))
    record("G0.example_sparsemax2_smooth4", na == 2 and nm == 4, sparsemax=na, smooth=nm)
    # fp16 / bf16 inputs are upcast and keep exact zeros
    for dt in (torch.float16, torch.bfloat16):
        s = torch.tensor([[0.0, -0.25, -0.5, -0.125]], dtype=dt)
        wm = mafw.smooth_compact_weights(s, 0.25)
        record(f"G0.upcast/{dt}", wm.dtype == torch.float32 and float(wm[0, 1]) == 0.0
               and float(wm[0, 2]) == 0.0, w=wm.tolist())


def check_smooth_derivatives():
    """Finite 1st and 2nd derivatives of w^sm across u in {0, 0.5, 1}, and C^2 joins."""
    t = 0.3
    out = {}
    ok = True
    for u in (0.0, 0.5, 1.0):
        d = torch.tensor(u * t, dtype=torch.float64, requires_grad=True)
        s = torch.stack([torch.tensor(0.0, dtype=torch.float64), -d,
                         torch.tensor(-5.0, dtype=torch.float64),
                         torch.tensor(-6.0, dtype=torch.float64)]).unsqueeze(0)
        w1 = mafw.smooth_compact_weights(s, t)[0, 1]
        g1, = torch.autograd.grad(w1, d, create_graph=True)
        g2, = torch.autograd.grad(g1, d)
        out[u] = (float(w1.detach()), float(g1.detach()), float(g2))
        ok &= all(math.isfinite(v) for v in out[u])
    # C^2 joins: the autograd second derivative just left and right of each join
    # (u = 0 and u = 1) tends to the same value (0) as the offset shrinks.  A
    # one-sided finite difference is NOT used: b''' jumps at the joins, so FD
    # second differences carry an O(h) bias of opposite sign on the two sides.
    def w2(dv):
        d = torch.tensor(dv, dtype=torch.float64, requires_grad=True)
        s = torch.stack([torch.zeros((), dtype=torch.float64), -d,
                         torch.tensor(-5.0, dtype=torch.float64),
                         torch.tensor(-6.0, dtype=torch.float64)]).unsqueeze(0)
        g1, = torch.autograd.grad(mafw.smooth_compact_weights(s, t)[0, 1], d, create_graph=True)
        g2, = torch.autograd.grad(g1, d)
        return float(g2)
    joins = {}
    for d0 in (0.0, t):
        seq = [(w2(d0 - e), w2(d0 + e)) for e in (1e-3, 1e-5, 1e-7)]
        joins[d0] = seq
        gaps = [abs(l - r) for l, r in seq]
        ok &= gaps[-1] < 1e-3 and gaps[0] > gaps[1] > gaps[2]
    # b(u) factored == expanded away from u ~ 1, and exact 0 at u = 1
    u = torch.linspace(0, 1, 10001, dtype=torch.float64)
    bf = (1 - u) ** 3 * (1 + 3 * u + 6 * u ** 2)
    be = 1 - u ** 3 * (10 - 15 * u + 6 * u ** 2)
    ok &= float((bf - be).abs().max()) < 1e-12 and float(bf[-1]) == 0.0
    u32 = torch.linspace(0.999, 1.0, 1001, dtype=torch.float32)
    be32 = 1 - u32 ** 3 * (10 - 15 * u32 + 6 * u32 ** 2)
    bf32 = (1 - u32) ** 3 * (1 + 3 * u32 + 6 * u32 ** 2)
    record("G0.smooth_derivatives", ok, values={str(k): v for k, v in out.items()},
           second_derivative_one_sided={str(k): v for k, v in joins.items()},
           expanded_fp32_min_near_1=float(be32.min()), factored_fp32_min_near_1=float(bf32.min()),
           expanded_fp32_negative_count=int((be32 < 0).sum()))


# ---------------------------------------------------------------------------
# G0.2 planar row-vector alignment and isometric vectorisations
# ---------------------------------------------------------------------------

def M(w):
    return torch.stack([torch.stack([w[..., 0], -w[..., 1]], -1),
                        torch.stack([w[..., 1], w[..., 0]], -1)], -2)


def cubic_vector(X):
    return ((X ** 2).sum(-1, keepdim=True) * X).sum(-2)


def check_planar():
    g = torch.Generator().manual_seed(1)
    for dtype in (torch.float32, torch.float64):
        X = torch.randn(2000, 8, 2, generator=g, dtype=dtype)
        X = X - X.mean(-2, keepdim=True)
        X = X / X.flatten(1).norm(dim=1)[:, None, None]
        th = torch.rand(2000, generator=g, dtype=dtype) * 2 * math.pi
        R = torch.stack([torch.stack([th.cos(), -th.sin()], -1),
                         torch.stack([th.sin(), th.cos()], -1)], -2)
        Xr = X @ R.transpose(-1, -2)
        t = 0.05

        def Z(X, transpose=False):
            v = cubic_vector(X)
            vt = v / v.norm(dim=-1, keepdim=True).clamp_min(t)
            Mv = M(vt)
            return X @ (Mv.transpose(-1, -2) if transpose else Mv)
        v, vr = cubic_vector(X), cubic_vector(Xr)
        eqv = float((vr - (R @ v.unsqueeze(-1)).squeeze(-1)).abs().max())
        d = float((Z(Xr) - Z(X)).abs().max())
        dT = float((Z(Xr, True) - Z(X, True)).abs().max())
        record(f"G0.planar_Z=X@M(v)/{str(dtype)[6:]}", d < TOL[dtype] and dT > 1e-2,
               max_abs_invariance=d, with_transpose_max_abs=dT, v_equivariance=eqv)


def vec_iso_real(q):
    i, j = torch.triu_indices(4, 4, 1)
    return torch.cat([q ** 2, math.sqrt(2) * q[..., i] * q[..., j]], -1)


def vec_iso_complex(z):          # z: (...,4) real view (Re z1, Im z1, Re z2, Im z2)
    z1 = torch.complex(z[..., 0], z[..., 1]); z2 = torch.complex(z[..., 2], z[..., 3])
    c = z1 * z2.conj()
    return torch.stack([z1.abs() ** 2, z2.abs() ** 2, math.sqrt(2) * c.real,
                        math.sqrt(2) * c.imag], -1)


def check_isometric():
    g = torch.Generator().manual_seed(2)
    q = torch.randn(5000, 4, generator=g, dtype=torch.float64); q = q / q.norm(dim=1, keepdim=True)
    p = torch.randn(5000, 4, generator=g, dtype=torch.float64); p = p / p.norm(dim=1, keepdim=True)
    Hq, Hp = q[:, :, None] * q[:, None, :], p[:, :, None] * p[:, None, :]
    e1 = float(((vec_iso_real(q) - vec_iso_real(p)).norm(dim=1) - (Hq - Hp).flatten(1).norm(dim=1)).abs().max())
    zq = torch.view_as_complex(q.reshape(-1, 2, 2).contiguous())
    zp = torch.view_as_complex(p.reshape(-1, 2, 2).contiguous())
    Gq = zq[:, :, None] * zq[:, None, :].conj(); Gp = zp[:, :, None] * zp[:, None, :].conj()
    e2 = float(((vec_iso_complex(q) - vec_iso_complex(p)).norm(dim=1) - (Gq - Gp).flatten(1).abs().norm(dim=1)).abs().max())
    # Lipschitz on S^3 is sqrt(2): sup ratio over close pairs approaches sqrt(2), never exceeds
    eps = torch.randn(5000, 4, generator=g, dtype=torch.float64) * 1e-4
    q2 = (q + eps) / (q + eps).norm(dim=1, keepdim=True)
    r1 = (vec_iso_real(q2) - vec_iso_real(q)).norm(dim=1) / (q2 - q).norm(dim=1)
    r1all = (vec_iso_real(q) - vec_iso_real(p)).norm(dim=1) / (q - p).norm(dim=1)
    r2 = (vec_iso_complex(q2) - vec_iso_complex(q)).norm(dim=1) / (q2 - q).norm(dim=1)
    r2all = (vec_iso_complex(q) - vec_iso_complex(p)).norm(dim=1) / (q - p).norm(dim=1)
    s2 = math.sqrt(2)
    ok = e1 < 1e-12 and e2 < 1e-12 and float(r1all.max()) <= s2 + 1e-9 and float(r2all.max()) <= s2 + 1e-9 \
        and float(r1.max()) > s2 - 1e-2 and float(r2.max()) > s2 - 1e-2
    record("G0.sqrt2_isometric_vectorisation", ok, real_frob_err=e1, complex_frob_err=e2,
           real_max_ratio=float(max(r1.max(), r1all.max())),
           complex_max_ratio=float(max(r2.max(), r2all.max())))


# ---------------------------------------------------------------------------
# G0.3 end-to-end exact invariance of every method claiming it (C4 images)
# ---------------------------------------------------------------------------

def frame_predict(encoder, x, scores, kind, t=None, u=None, p=None):
    if kind in ("sparsemax", "smooth", "softmax", "uniform", "hard"):
        w = mafw.weights_for(kind, scores, t)
    elif kind == "randalloc":
        w = mafw.random_allocation_weights(scores, u, p)
    else:
        raise ValueError(kind)
    return mafw.dense_weighted_forward(encoder, mafw.c4_orbit(x), w)


def rep_predict(encoder, x, scores, kind, t):
    orb = mafw.c4_orbit(x)
    if kind == "zerofade":
        fade = mafw.zero_fade_factor(scores, t)
        k = scores.argmax(-1)
        c = orb[torch.arange(x.shape[0]), k]
        return encoder(fade.to(x.dtype)[:, None, None, None] * c)
    w = mafw.weights_for(kind, scores, t).to(x.dtype)
    return encoder((w[:, :, None, None, None] * orb).sum(1))


def check_invariance():
    for dtype in (torch.float32, torch.float64):
        torch.manual_seed(0)
        enc = SmallCNNv3(width=8, norm="bn").to(DEV, dtype).eval()
        g = torch.Generator().manual_seed(3)
        x = torch.rand(48, 3, 96, 96, generator=g).to(DEV, dtype)
        # C2-symmetric images (exact 2-way ties in the polynomial score) and
        # C4-symmetric images (exact all-way ties)
        a = torch.rand(16, 3, 96, 96, generator=g).to(DEV, dtype)
        c2 = 0.5 * (a + mafw.rot(a, 2))
        c4 = 0.25 * sum(mafw.rot(a, k) for k in range(4))
        sets = {"random": x, "c2_symmetric": c2, "c4_symmetric": c4}
        for sname, xs in sets.items():
            sc = mafw.c4_scores(xs)
            gap = mafw.margin(sc)
            t = float(gap.median()) * 1.5 + 1e-12
            u8 = (xs.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)
            u_hash = torch.tensor(mafw.orbit_hash_batch(u8), device=DEV)
            for j in (1, 2, 3):
                xr = mafw.rot(xs, j)
                scr = mafw.c4_scores(xr)
                d_scores = float((scr - torch.roll(sc, -j, dims=1)).abs().max())
                u8r = (xr.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)
                ur = torch.tensor(mafw.orbit_hash_batch(u8r), device=DEV)
                with torch.no_grad():
                    for kind in ("sparsemax", "smooth", "softmax", "uniform"):
                        d = float((frame_predict(enc, xr, scr, kind, t)
                                   - frame_predict(enc, xs, sc, kind, t)).abs().max())
                        record(f"G0.invariance/{kind}/{str(dtype)[6:]}/{sname}/rot{j}",
                               d < TOL[dtype], max_abs=d, score_equivariance=d_scores)
                    d = float((frame_predict(enc, xr, scr, "randalloc", u=ur, p=0.5)
                               - frame_predict(enc, xs, sc, "randalloc", u=u_hash, p=0.5)).abs().max())
                    record(f"G0.invariance/randalloc/{str(dtype)[6:]}/{sname}/rot{j}",
                           d < TOL[dtype] and bool((ur == u_hash).all()), max_abs=d)
                    for kind in ("sparsemax", "softmax", "zerofade"):
                        d = float((rep_predict(enc, xr, scr, kind, t)
                                   - rep_predict(enc, xs, sc, kind, t)).abs().max())
                        record(f"G0.invariance/rep_{kind}/{str(dtype)[6:]}/{sname}/rot{j}",
                               d < TOL[dtype], max_abs=d)
                    if sname == "random":                 # Hard only off the tie set
                        d = float((frame_predict(enc, xr, scr, "hard")
                                   - frame_predict(enc, xs, sc, "hard")).abs().max())
                        record(f"G0.invariance/hard_off_tie/{str(dtype)[6:]}/rot{j}",
                               d < TOL[dtype], max_abs=d, min_gap=float(gap.min()))
        # injected exactly-equivariant score vectors: ties and transition boundaries
        for cname, s in score_cases(dtype, 0.25).items():
            s = s[:24].to(DEV)
            xs = x[:24]
            for j in (1, 2, 3):
                with torch.no_grad():
                    for kind in ("sparsemax", "smooth"):
                        d = float((frame_predict(enc, mafw.rot(xs, j), torch.roll(s, -j, 1), kind, 0.25)
                                   - frame_predict(enc, xs, s, kind, 0.25)).abs().max())
                        record(f"G0.invariance_injected/{kind}/{str(dtype)[6:]}/{cname}/rot{j}",
                               d < TOL[dtype], max_abs=d)
        # invariant spectrum classifier
        net = InvariantSpectrumNet().to(DEV, dtype).eval()
        with torch.no_grad():
            d = max(float((net(mafw.rot(x, j)) - net(x)).abs().max()) for j in (1, 2, 3))
        record(f"G0.invariance/spectrum_classifier/{str(dtype)[6:]}", d < TOL[dtype], max_abs=d)


# ---------------------------------------------------------------------------
# G2 dense vs sparse equivalence (outputs and parameter gradients)
# ---------------------------------------------------------------------------

def check_equivalence():
    for dtype, tol in ((torch.float32, 1e-6), (torch.float64, 1e-12)):
        torch.manual_seed(0)
        enc = SmallCNNv3(width=24, norm="bn").to(DEV, dtype).eval()
        g = torch.Generator().manual_seed(4)
        x = torch.rand(64, 3, 96, 96, generator=g).to(DEV, dtype)
        sc = mafw.c4_scores(x)
        gap = mafw.margin(sc)
        # away from kinks: t at the midpoint of the widest spacing between
        # consecutive ordered gaps s_(1)-s_(j) near the 40% margin quantile
        allg = torch.sort(mafw.ordered_gaps(sc).flatten()).values
        lo_i, hi_i = int(0.2 * allg.numel()), int(0.6 * allg.numel())
        sp = allg[lo_i + 1:hi_i] - allg[lo_i:hi_i - 1]
        i = int(sp.argmax()) + lo_i
        t = float(0.5 * (allg[i] + allg[i + 1]))
        for kind in ("sparsemax", "smooth"):
            w = mafw.weights_for(kind, sc, t).to(dtype)
            # away from kinks: no score difference within 1e-6 t of the boundary
            dists = ((sc.amax(-1, keepdim=True) - sc) - t).abs()
            orb = mafw.c4_orbit(x)
            r = torch.randn(64, 2, generator=g).to(DEV, dtype)
            res = {}
            for name, fn in (("dense", lambda: mafw.dense_weighted_forward(enc, orb, w)),
                             ("dynamic_det", lambda: mafw.dynamic_sparse_forward(enc, orb, w, True)),
                             ("dynamic_index_add", lambda: mafw.dynamic_sparse_forward(enc, orb, w, False)),
                             ("bucketed", lambda: mafw.bucketed_sparse_forward(enc, orb, w))):
                enc.zero_grad(set_to_none=True)
                out = fn()
                (out * r).sum().backward()
                grads = torch.cat([p.grad.flatten() for p in enc.parameters()])
                res[name] = (out.detach(), grads.detach())
            o0, g0 = res["dense"]
            for name in ("dynamic_det", "dynamic_index_add", "bucketed"):
                o, gr = res[name]
                do = float((o - o0).abs().max())
                dg = float((gr - g0).abs().max())
                dg_rel = dg / float(g0.abs().max())
                record(f"G2.equivalence/{kind}/{str(dtype)[6:]}/{name}",
                       do < tol and dg_rel < tol, out_max_abs=do, grad_max_abs=dg,
                       grad_max_rel=dg_rel, mean_n_eval=float(mafw.n_eval(w).float().mean()),
                       min_boundary_distance=float(dists.min()))
        # B = 1 slicing path
        for i in range(4):
            w1 = mafw.sparsemax_weights(sc[i:i + 1], t).to(dtype)
            with torch.no_grad():
                a = mafw.dense_weighted_forward(enc, mafw.c4_orbit(x[i:i + 1]), w1)
                b = mafw.bucketed_sparse_forward(enc, mafw.c4_orbit(x[i:i + 1]), w1)
            record(f"G2.equivalence/B1/{str(dtype)[6:]}/sample{i}",
                   float((a - b).abs().max()) < tol, max_abs=float((a - b).abs().max()),
                   n_eval=int(mafw.n_eval(w1)))


def check_allocation():
    """Histogram-matched allocation reproduces the requested support histogram."""
    g = torch.Generator().manual_seed(5)
    s = torch.randn(200000, 4, generator=g, dtype=torch.float64)
    u = torch.rand(200000, generator=g, dtype=torch.float64)
    u2 = torch.rand(200000, generator=g, dtype=torch.float64)
    hist = [0.7, 0.15, 0.1, 0.05]
    w = mafw.histogram_allocation_weights(s, u, u2, hist)
    emp = [float((mafw.n_eval(w) == k).double().mean()) for k in (1, 2, 3, 4)]
    ok = max(abs(a - b) for a, b in zip(emp, hist)) < 5e-3 and \
        float((w.sum(-1) - 1).abs().max()) < 1e-12
    record("G0.histogram_allocation", ok, requested=hist, empirical=emp)
    p = 0.35 / 3
    w = mafw.random_allocation_weights(s, u, p)
    record("G0.random_allocation_budget", abs(float(mafw.n_eval(w).double().mean()) - 1.35) < 5e-3,
           mean_n=float(mafw.n_eval(w).double().mean()))


def main():
    check_weights()
    check_smooth_derivatives()
    check_planar()
    check_isometric()
    check_allocation()
    check_invariance()
    check_equivalence()
    n = len(RESULTS["checks"])
    RESULTS["summary"] = {"n_checks": n, "n_failed": len(FAILED), "failed": FAILED,
                          "G0_pass": not any(f.startswith("G0") for f in FAILED),
                          "G2_equivalence_pass": not any(f.startswith("G2") for f in FAILED)}
    RESULTS["meta"] = {"git_sha": mafw.git_sha(), "git_dirty": mafw.git_dirty(),
                       "hardware": mafw.hardware_info(),
                       "tf32": False, "cudnn_deterministic": True}
    mafw.dump_json(RESULTS, os.path.join(mafw.LOG_DIR, "stage_a_gates.json"))
    print(f"\n{n - len(FAILED)}/{n} checks passed")
    for f in FAILED:
        print("  FAILED:", f)
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
