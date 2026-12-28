"""Stage D2 -- exact-invariant neural feasible upper bounds on S^3 and planar point clouds.

Orbit distortion (expected orbit defect)  E_P(f) = E[d(f(X), G X)],  P uniform.

Arms
  A  C2 (antipodal) on S^3, exact 2-point average  f = (L/2)(psi(q) + psi(-q)),  psi: R^4 -> R^4
  B  C2 Veronese  f = (L/sqrt2) psi(vec_iso(q q^T)),  psi: R^10 -> R^4
  C  SO(2) Hopf (z -> e^{i th} z on S^3 in C^2)  f = (L/sqrt2) psi(vec_iso(z z^*)),  psi: R^4 -> R^4
  D  analytic Hopf clip  g_t(z) = z conj(z1) / max(|z1|, t)       (E = t^2/3 exactly)
  F  trivial bundle S^1 x S^2 (SO(2) on the S^1 factor): global section, zero defect at L = 1
  E  centred planar point clouds, N = 8, ||X||_F = 1: scalar-attenuated eigenaxis+sign
     a_t(X) C_axis-sign(X) vs direct cubic vector Z_t(X) = X M(v_t(X)), Lip_cert(Z_t) <= 1 + 3/t

psi is a certified 1-Lipschitz network: Bjorck-orthonormalised linear maps (||W||_op <= 1,
verified by power iteration and rescaled if needed) and GroupSort(2) activations, so f
is L-Lipschitz by construction (vec_iso has Lipschitz constant sqrt2 on S^3 exactly).
These are LEARNED FEASIBLE UPPER BOUNDS on the optimal distortion at Lipschitz budget L.

Training: 50% uniform S^3 + 25% tube {|x1| < 2/L} + 25% adaptive high-error buffer
(uniform geodesic caps around stored high-error points), with exact importance weights
p_unif / q_mix.  Evaluation: an independent uniform draw of 2e6 points, plus a
stratified (by |x1|^2, which is Uniform[0,1] on S^3) variance check.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mafw  # noqa: E402

DEV = os.environ.get("D2_DEV", "cuda")
torch.set_num_threads(int(os.environ.get("D2_THREADS", "4")))
OUT = os.path.join(mafw.LOG_DIR, "d2")
LS = (2, 4, 8, 16, 32, 64)
SEEDS = (0, 1, 2, 3, 4)
S2 = math.sqrt(2.0)


# ---------------------------------------------------------------------------
# certified 1-Lipschitz network
# ---------------------------------------------------------------------------

def bjorck(W, iters=25, exact_prescale=False):
    """Orthonormalise W (rows if wide, cols if tall) -> all singular values ~ 1.

    Pre-scaling by the Frobenius norm (>= spectral norm) keeps sigma <= 1 so the
    iteration converges, and needs no SVD / host sync during training.
    """
    tall = W.shape[0] >= W.shape[1]
    A = W if tall else W.t()
    nrm = torch.linalg.matrix_norm(A, ord=2) if exact_prescale else A.norm()
    A = A / (nrm.detach() + 1e-12)
    for _ in range(iters):
        A = 1.5 * A - 0.5 * A @ (A.t() @ A)
    return A if tall else A.t()


class OrthoLinear(nn.Module):
    def __init__(self, din, dout):
        super().__init__()
        self.W = nn.Parameter(torch.empty(dout, din))
        nn.init.orthogonal_(self.W)
        self.b = nn.Parameter(torch.zeros(dout))
        # learnable per-output gains in (0, 1]: diag(g) @ Bjorck(W) keeps ||.||_op <= 1 but,
        # unlike a pure gradient-norm-preserving layer, can represent flat regions
        self.g = nn.Parameter(torch.full((dout,), 4.0))
        self.frozen = None

    def weight(self):
        if self.frozen is not None:
            return self.frozen
        return torch.sigmoid(self.g)[:, None] * bjorck(self.W)

    def certify(self):
        """Freeze a certified weight: rescale by max(1, sigma_max) after Bjorck."""
        with torch.no_grad():
            W = torch.sigmoid(self.g)[:, None] * bjorck(self.W, iters=80, exact_prescale=True)
            s = float(torch.linalg.matrix_norm(W, ord=2))
            self.frozen = W / max(1.0, s)
            return s

    def forward(self, x):
        return x @ self.weight().t() + self.b


def groupsort2(x):
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([torch.minimum(a, b), torch.maximum(a, b)], -1).flatten(-2)


class LipNet(nn.Module):
    def __init__(self, din, dout, width=128, depth=3):
        super().__init__()
        dims = [din] + [width] * depth + [dout]
        self.layers = nn.ModuleList(OrthoLinear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x):
        for i, l in enumerate(self.layers):
            x = l(x)
            if i < len(self.layers) - 1:
                x = groupsort2(x)
        return x

    def certify(self):
        return [l.certify() for l in self.layers]


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def unif_s3(n, gen=None, dtype=torch.float32):
    x = torch.randn(n, 4, generator=gen, device=DEV, dtype=dtype)
    return x / x.norm(dim=1, keepdim=True)


def tube_s3(n, h, gen=None):
    """Uniform on {x in S^3 : |(x1,x2)| < h} -- for the C2 arms we use the same set
    ({|z1| < h} with z1 = x1 + i x2): |z1|^2 ~ U[0,1], so P = h^2."""
    u = torch.rand(n, generator=gen, device=DEV) * h ** 2            # |z1|^2
    a = torch.rand(n, generator=gen, device=DEV) * 2 * math.pi
    b = torch.rand(n, generator=gen, device=DEV) * 2 * math.pi
    r1, r2 = u.sqrt(), (1 - u).sqrt()
    return torch.stack([r1 * a.cos(), r1 * a.sin(), r2 * b.cos(), r2 * b.sin()], -1)


AREA_S3 = 2 * math.pi ** 2


def cap_area(rho):
    return math.pi * (2 * rho - math.sin(2 * rho))


def cap_sample(centers, rho, n, gen=None):
    """Uniform samples in geodesic caps of radius rho around random centres.

    The polar angle has density ∝ sin^2(theta) on [0, rho]; it is drawn by inverting
    its CDF (theta - sin theta cos theta) on a fine grid -- no rejection loop, so no
    host synchronisation.
    """
    k = torch.randint(0, centers.shape[0], (n,), generator=gen, device=DEV)
    c = centers[k]
    grid = torch.linspace(0, rho, 4097, device=DEV, dtype=torch.float64)
    cdf = grid - torch.sin(grid) * torch.cos(grid)
    cdf = cdf / cdf[-1]
    u = torch.rand(n, generator=gen, device=DEV, dtype=torch.float64)
    i = torch.searchsorted(cdf, u).clamp(1, 4096)
    w = (u - cdf[i - 1]) / (cdf[i] - cdf[i - 1]).clamp_min(1e-300)
    th = (grid[i - 1] + w * (grid[i] - grid[i - 1])).float()
    v = torch.randn(n, 4, generator=gen, device=DEV)
    v = v - (v * c).sum(-1, keepdim=True) * c
    v = v / v.norm(dim=1, keepdim=True)
    return th.cos()[:, None] * c + th.sin()[:, None] * v


def cap_density(x, centers, rho):
    """Mixture-of-caps density (w.r.t. surface measure)."""
    inside = ((x @ centers.t()).clamp(-1, 1).acos() < rho).float()
    return inside.mean(-1) / cap_area(rho)


def d_c2(y, q):
    return torch.minimum((y - q).norm(dim=-1), (y + q).norm(dim=-1))


def d_so2(y, z):
    """min_theta ||y - e^{i theta} z|| for y, z in C^2 = R^4 (z unit).

    Computed as ||y - (<z,y>/|<z,y>|) z|| (the optimal phase applied explicitly) rather
    than sqrt(|y|^2 + |z|^2 - 2|<z,y>|), which cancels catastrophically in fp32 and adds
    a spurious ~3e-4 to every distance.
    """
    yc = torch.complex(y[..., 0::2], y[..., 1::2])
    zc = torch.complex(z[..., 0::2], z[..., 1::2])
    ip = (zc.conj() * yc).sum(-1)
    ph = ip / ip.abs().clamp_min(1e-30)
    return (yc - ph[..., None] * zc).abs().square().sum(-1).clamp_min(0).sqrt()


def vec_iso_real(q):
    i, j = torch.triu_indices(4, 4, 1, device=q.device)
    return torch.cat([q ** 2, S2 * q[..., i] * q[..., j]], -1)


def vec_iso_complex(z):
    z1 = torch.complex(z[..., 0], z[..., 1]); z2 = torch.complex(z[..., 2], z[..., 3])
    c = z1 * z2.conj()
    return torch.stack([z1.abs() ** 2, z2.abs() ** 2, S2 * c.real, S2 * c.imag], -1)


def ball_proj(y):
    """Euclidean projection onto closed unit ball B_1(0) in R^4.

    Exact 1-Lipschitz and O(4)-equivariant, so composing an L-Lipschitz G-invariant
    map f: S^3 -> R^4 with ball_proj preserves exact G-invariance and certified
    Lipschitz bound Lip_{S^3}(ball_proj o f) <= L while preventing facet sag outside
    the active collar from scaling with L.
    """
    return y / y.norm(dim=-1, keepdim=True).clamp_min(1.0)


ARMS = {
    "A": {"din": 4, "dist": d_c2,
          "f": lambda psi, x, L: ball_proj((L / 2) * (psi(x) + psi(-x)))},
    "B": {"din": 10, "dist": d_c2,
          "f": lambda psi, x, L: ball_proj((L / S2) * psi(vec_iso_real(x)))},
    "C": {"din": 4, "dist": d_so2,
          "f": lambda psi, x, L: ball_proj((L / S2) * psi(vec_iso_complex(x)))},
}


def train_arm(arm, L, seed, steps=3000, batch=4096, lr=None, init_state=None):
    spec = ARMS[arm]
    if lr is None:
        lr = 3e-3 / math.sqrt(max(1.0, L / 2.0)) if init_state is not None else 3e-3
    gen = torch.Generator(device=DEV).manual_seed(1000 * seed + L)
    torch.manual_seed(seed)
    psi = LipNet(spec["din"], 4).to(DEV)
    if init_state is not None:
        psi.load_state_dict(init_state)
        for layer in psi.layers:
            layer.frozen = None
    opt = torch.optim.Adam(psi.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    h = min(2.0 / L, 1.0)
    rho = min(0.5, 4.0 / L)
    buf = unif_s3(256, gen)
    nu, nt = batch // 2, batch // 4
    nb = batch - nu - nt
    for st in range(steps):
        x = torch.cat([unif_s3(nu, gen), tube_s3(nt, h, gen), cap_sample(buf, rho, nb, gen)])
        p_u = 1.0 / AREA_S3
        z1sq = x[:, 0] ** 2 + x[:, 1] ** 2
        p_t = (z1sq < h ** 2).float() / (AREA_S3 * h ** 2)
        q = 0.5 * p_u + 0.25 * p_t + 0.25 * cap_density(x, buf, rho)
        iw = p_u / q
        d = spec["dist"](spec["f"](psi, x, float(L)), x)
        loss = (iw * d).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if st % 50 == 0:                       # refresh adaptive high-error buffer
            with torch.no_grad():
                xs = unif_s3(16384, gen)
                ds = spec["dist"](spec["f"](psi, xs, float(L)), xs)
                buf = xs[torch.topk(ds, 256).indices]
    raw_state = {k: v.detach().clone() for k, v in psi.state_dict().items()}
    sig = psi.certify()
    return psi, sig, raw_state


@torch.no_grad()
def evaluate(fn, dist, n=2_000_000, seed=12345, chunks=10):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    ds, z1 = [], []
    for _ in range(chunks):
        x = unif_s3(n // chunks, gen)
        y = fn(x).double()
        ds.append(dist(y, x.double())); z1.append(x[:, 0] ** 2 + x[:, 1] ** 2)
    d, u = torch.cat(ds), torch.cat(z1)
    mean, se = float(d.mean()), float(d.std() / math.sqrt(d.numel()))
    # stratified check: |z1|^2 ~ U[0,1] -> 20 equal-probability strata
    strata = torch.clamp((u * 20).long(), max=19)
    sm = torch.stack([d[strata == k].mean() for k in range(20)])
    sv = torch.stack([d[strata == k].var() / (strata == k).sum() for k in range(20)])
    return {"mean": mean, "se": se, "stratified_mean": float(sm.mean()),
            "stratified_se": float(sv.sum().sqrt() / 20), "max": float(d.max()), "n": int(d.numel())}


@torch.no_grad()
def empirical_lip(fn, n=200000, eps=1e-4, seed=7, tube_h=None):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    if tube_h is not None and tube_h < 1.0:
        x = torch.cat([unif_s3(n // 2, gen), tube_s3(n - n // 2, tube_h, gen)])
    else:
        x = unif_s3(n, gen)
    y = x + eps * torch.randn(x.shape[0], 4, generator=gen, device=DEV)
    y = y / y.norm(dim=1, keepdim=True)
    return float(((fn(x) - fn(y)).norm(dim=1) / (x - y).norm(dim=1)).max())


def hopf_clip(t):
    def g(z):
        z1 = torch.complex(z[:, 0], z[:, 1])
        ph = z1.conj() / torch.clamp(z1.abs(), min=t)
        zc = torch.complex(z[:, 0::2], z[:, 1::2]) * ph[:, None]
        return torch.stack([zc[:, 0].real, zc[:, 0].imag, zc[:, 1].real, zc[:, 1].imag], -1)
    return g


# ---------------------------------------------------------------------------
# Arm E: planar point clouds
# ---------------------------------------------------------------------------

def clouds(n, N=8, gen=None):
    X = torch.randn(n, N, 2, generator=gen, device=DEV, dtype=torch.float64)
    X = X - X.mean(1, keepdim=True)
    return X / X.flatten(1).norm(dim=1)[:, None, None]


def to_c(X):
    return torch.complex(X[..., 0], X[..., 1])


def d_planar(Y, X):
    y, x = to_c(Y), to_c(X)
    ip = (x.conj() * y).sum(-1).abs()
    return (Y.flatten(1).square().sum(-1) + X.flatten(1).square().sum(-1) - 2 * ip).clamp_min(0).sqrt()


def direct_vector(t):
    def f(X):
        x = to_c(X)
        v = (x.abs() ** 2 * x).sum(-1)
        vt = v / torch.clamp(v.abs(), min=t)
        z = x * vt.conj()[:, None]
        return torch.stack([z.real, z.imag], -1)
    return f


def axis_sign(t):
    """a_t(X) C(X): eigenaxis frame with third-moment sign; attenuation by
    a_t = clip(|m3|/t,0,1) * clip(gap/t,0,1) (both failure sets attenuated)."""
    def f(X):
        C = X.transpose(1, 2) @ X
        ev, V = torch.linalg.eigh(C)
        e = V[..., 1]                                   # principal axis (sign arbitrary)
        proj = (X * e[:, None, :]).sum(-1)
        m3 = (proj ** 3).sum(-1)
        s = torch.where(m3 >= 0, 1.0, -1.0).to(X.dtype)
        e = e * s[:, None]
        ec = torch.complex(e[:, 0], e[:, 1])
        z = to_c(X) * ec.conj()[:, None]                # rotate e onto the x-axis
        a = (m3.abs() / t).clamp(max=1) * ((ev[:, 1] - ev[:, 0]) / t).clamp(max=1)
        z = z * a[:, None]
        return torch.stack([z.real, z.imag], -1)
    return f


@torch.no_grad()
def planar_lip(fn, n=400000, eps=1e-5, seed=3):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    X = clouds(n, gen=gen)
    Y = X + eps * torch.randn(X.shape, generator=gen, device=DEV, dtype=X.dtype)
    Y = Y - Y.mean(1, keepdim=True)
    Y = Y / Y.flatten(1).norm(dim=1)[:, None, None]
    r = (fn(X) - fn(Y)).flatten(1).norm(dim=1) / (X - Y).flatten(1).norm(dim=1)
    return float(r.max()), float(torch.quantile(r.float(), 0.999))


def arm_e():
    gen = torch.Generator(device=DEV).manual_seed(99)
    X = clouds(2_000_000, gen=gen)
    out = {}
    v = (to_c(X).abs() ** 2 * to_c(X)).sum(-1).abs()
    C = X.transpose(1, 2) @ X
    ev, V = torch.linalg.eigh(C)
    m3 = (((X * V[..., 1][:, None, :]).sum(-1)) ** 3).sum(-1).abs()
    gap = ev[:, 1] - ev[:, 0]
    for t in (0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125):
        r = {}
        for name, fam in (("direct_vector", direct_vector), ("axis_sign_attenuated", axis_sign)):
            f = fam(t)
            d = torch.cat([d_planar(f(X[i:i + 500000]), X[i:i + 500000]) for i in range(0, X.shape[0], 500000)])
            lmax, l999 = planar_lip(f)
            r[name] = {"E": float(d.mean()), "se": float(d.std() / math.sqrt(d.numel())),
                       "lip_emp_max": lmax, "lip_emp_q999": l999}
        r["direct_vector"]["lip_cert"] = 1 + 3 / t
        r["F_v(t)"] = float((v < t).double().mean())
        r["P(|m3|<t)"] = float((m3 < t).double().mean())
        r["P(gap<t)"] = float((gap < t).double().mean())
        out[str(t)] = r
        print("E", t, {k: (round(v["E"], 6), round(v["lip_emp_max"], 1)) for k, v in r.items() if isinstance(v, dict)}, flush=True)
    return out


def loglog_slope(xs, ys):
    xs, ys = np.log(np.asarray(xs, float)), np.log(np.asarray(ys, float))
    A = np.vstack([xs, np.ones_like(xs)]).T
    sl, ic = np.linalg.lstsq(A, ys, rcond=None)[0]
    return float(sl)


def main(arms=("A", "B", "C"), summarise=True, Ls=LS, seeds=SEEDS):
    os.makedirs(OUT, exist_ok=True)
    overwrite = bool(int(os.environ.get("D2_OVERWRITE", "0")))
    steps = int(os.environ.get("D2_STEPS", "3000"))
    path = os.path.join(OUT, "d2_bounds.json")
    for arm in arms:
        for seed in seeds:
            prev_state = None
            for L in sorted(Ls):
                key = f"{arm}/L={L}/seed{seed}"
                part = os.path.join(OUT, "learned", f"{arm}_L{L}_seed{seed}.json")
                if os.path.exists(part) and not overwrite:
                    continue
                psi, sig, prev_state = train_arm(arm, L, seed, steps=steps, init_state=prev_state)
                fn = lambda x, psi=psi, L=L, arm=arm: ARMS[arm]["f"](psi, x, float(L))  # noqa: E731
                ev = evaluate(fn, ARMS[arm]["dist"])
                ev["certified_layer_sigma_before_rescale"] = sig
                ev["lip_budget"] = L
                ev["lip_empirical"] = empirical_lip(fn, tube_h=min(1.0, 2.0 / L))
                ev["device"], ev["train_batch"], ev["train_steps"] = DEV, 4096, steps
                ev["ball_projection"] = True
                ev["warm_started"] = L > min(Ls)
                mafw.dump_json(ev, part)
                print(key, round(ev["mean"], 6), "lip_emp", round(ev["lip_empirical"], 3), flush=True)
    if not summarise:
        return
    res = {"learned": {}, "analytic": {}}
    for arm in ("A", "B", "C"):
        for L in LS:
            for seed in SEEDS:
                res["learned"][f"{arm}/L={L}/seed{seed}"] = mafw_load(
                    os.path.join(OUT, "learned", f"{arm}_L{L}_seed{seed}.json"))
    # analytic Hopf clip (Arm D) and trivial bundle (Arm F)
    for t in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
        g = hopf_clip(t)
        ev = evaluate(g, d_so2)
        ev["exact_t2_over_3"] = t ** 2 / 3
        ev["lip_empirical"] = empirical_lip(g)
        res["analytic"][f"D/t={t}"] = ev
    for a in (2, 4, 8, 16, 32, 64):           # analytic C2 reference: q * clip(a q1, -1, 1)
        g = lambda q, a=a: q * torch.clamp(a * q[:, 0:1], -1, 1)  # noqa: E731
        ev = evaluate(g, d_c2)
        ev["lip_empirical"] = empirical_lip(g)
        res["analytic"][f"C2clip/a={a}"] = ev
    gen = torch.Generator(device=DEV).manual_seed(5)
    th = torch.rand(1_000_000, generator=gen, device=DEV) * 2 * math.pi
    p = torch.randn(1_000_000, 3, generator=gen, device=DEV); p = p / p.norm(dim=1, keepdim=True)
    u = torch.stack([th.cos(), th.sin()], -1)
    fsec = torch.cat([torch.tensor([1.0, 0.0], device=DEV).expand(1_000_000, 2), p], -1)
    # orbit distance on the S^1 factor: min over rotations of ||c - R u|| = 0 for unit c
    cu = fsec[:, :2]
    d = ((cu.norm(dim=1) - u.norm(dim=1)).abs() ** 2 + (fsec[:, 2:] - p).square().sum(-1)).sqrt()
    res["analytic"]["F/trivial_bundle_L=1"] = {"mean": float(d.mean()), "max": float(d.max()),
                                               "lip": 1.0}
    res["planar_E"] = arm_e()
    # slopes
    sl = {}
    for arm in ("A", "B", "C"):
        for s in SEEDS:
            xs = [L for L in LS if L >= 4]
            ys = [res["learned"][f"{arm}/L={L}/seed{s}"]["mean"] for L in xs]
            sl.setdefault(arm, []).append(loglog_slope(xs, ys))
    res["slopes_L>=4"] = {a: {"per_seed": v, "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
                          for a, v in sl.items()}
    ts = [0.05, 0.025, 0.0125, 0.00625, 0.003125]
    for name in ("direct_vector", "axis_sign_attenuated"):
        res["slopes_L>=4"][f"E/{name}/vs_t"] = loglog_slope(ts, [res["planar_E"][str(t)][name]["E"] for t in ts])
        res["slopes_L>=4"][f"E/{name}/vs_lip_emp"] = loglog_slope(
            [res["planar_E"][str(t)][name]["lip_emp_max"] for t in ts],
            [res["planar_E"][str(t)][name]["E"] for t in ts])
    res["slopes_L>=4"]["C2clip/vs_a"] = loglog_slope([4, 8, 16, 32, 64], [res["analytic"][f"C2clip/a={a}"]["mean"] for a in (4, 8, 16, 32, 64)])
    td = [0.125, 0.0625, 0.03125, 0.015625]
    res["slopes_L>=4"]["D/vs_t"] = loglog_slope(td, [res["analytic"][f"D/t={t}"]["mean"] for t in td])
    res["git_sha"] = mafw.git_sha()
    mafw.dump_json(res, path)
    print(res["slopes_L>=4"])


def mafw_load(path):
    import json
    return json.load(open(path)) if os.path.exists(path) else None


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "learn":
        Ls = tuple(int(v) for v in sys.argv[3].split(",")) if len(sys.argv) > 3 else LS
        sd = tuple(int(v) for v in sys.argv[4].split(",")) if len(sys.argv) > 4 else SEEDS
        main(arms=tuple(sys.argv[2].split(",")), summarise=False, Ls=Ls, seeds=sd)
    else:
        main(arms=(), summarise=True)
