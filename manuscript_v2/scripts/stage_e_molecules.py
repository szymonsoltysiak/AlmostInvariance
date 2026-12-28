"""Stage E -- smooth molecular forces and fixed-physical-duration NVE (Gate G5).

  python stage_e_molecules.py train MOL ARMS SEEDS
  python stage_e_molecules.py gates MOL
  python stage_e_molecules.py nve MOL ARMS SEEDS

Data: revised MD17 (rMD17, DFT-PBE/def2-SVP), ColabFit CC0 mirror on Hugging Face
(figshare original blocked from this machine).  Units: Angstrom, eV, amu.
Everything runs in float64 on CPU (the GPU is shared; molecular models are tiny).

Arms (identical smooth SiLU energy MLP on physical Angstrom coordinates):
  raw_aug    Raw + SO(3) rotation augmentation
  hard       hard eigenframe (eigh of the centred covariance, V4 sign by third moments)
  zerofade   linear C^{0,1} zero-fade: E = phi(clip(g/t-1,0,1) C(X)) (collar force dead zone)
  sparsemax  sparsemax V4 frame averaging (C^{0,1} weights -> force jumps at support changes)
  smooth     C^2 compact-support pairwise-margin V4 averaging at matched E[N], with a C^2
             eigengap blend into a frame-free distance-invariant fallback near Sigma_eig
  ecse       ECSE-STYLE baseline: a simplified, global re-implementation of the smooth
             coordinate-system-ensemble idea (pozdnyakov2023smooth) -- NOT the published code
  dist       continuous pairwise-distance invariant (RBF x C^2 envelope + SiLU MLP)
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mafw  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.set_num_threads(int(os.environ.get("E_THREADS", "4")))
DATA = os.path.join(mafw.REPO, "data", "rmd17")
OUT = os.path.join(mafw.LOG_DIR, "e")
CK = os.path.join(mafw.REPO, "runs", "v3", "e")
MASS = {1: 1.008, 6: 12.011, 8: 15.999}
KB = 8.617333262e-5            # eV/K
TAU0_FS = 10.180505            # sqrt(amu A^2 / eV) in fs
V4 = torch.tensor([[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]])
N_TRAIN, N_VAL, N_TEST = 1000, 1000, 2000
ARMS = ("raw_aug", "hard", "zerofade", "sparsemax", "smooth", "ecse", "dist")


def b_quintic(u):
    u = u.clamp(0.0, 1.0)
    return (1 - u) ** 3 * (1 + 3 * u + 6 * u ** 2)


def load(mol):
    d = np.load(os.path.join(DATA, f"rmd17_{mol}.npz"))
    R, F, E, z = d["R"], d["F"], d["E"], d["z"]
    rng = np.random.default_rng(0)
    perm = rng.permutation(R.shape[0])
    sp = {"train": perm[:N_TRAIN], "val": perm[N_TRAIN:N_TRAIN + N_VAL],
          "test": perm[N_TRAIN + N_VAL:N_TRAIN + N_VAL + N_TEST]}
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a))  # noqa: E731
    return {k: (t(R[i]), t(F[i]), t(E[i])) for k, i in sp.items()}, torch.from_numpy(z), \
        {k: mafw.array_hash(i) for k, i in sp.items()}


# ---------------------------------------------------------------------------
# frames and scores
# ---------------------------------------------------------------------------

def eigframe(Xc):
    C = Xc.transpose(1, 2) @ Xc
    lam, V = torch.linalg.eigh(C)
    lam, V = lam.flip(-1), V.flip(-1)                      # descending
    det = torch.linalg.det(V)
    V = torch.cat([V[..., :2], V[..., 2:] * det[:, None, None]], -1)   # proper rotation
    return lam, V


def v4_scores(Xc, V):
    proj = Xc @ V
    scale = Xc.square().sum((1, 2)) ** 1.5
    m3 = (proj ** 3).sum(1) / scale[:, None]               # dimensionless third moments
    return m3 @ V4.t()                                     # s_g = sum_i g_i m3_i


def gap_rel(lam):
    return torch.minimum(lam[:, 0] - lam[:, 1], lam[:, 1] - lam[:, 2]) / lam.sum(-1)


class MLP(nn.Module):
    def __init__(self, din, width=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class DistFeat(nn.Module):
    def __init__(self, n_atoms, k=16, r_min=0.5, r_max=5.0, r_cut=6.0):
        super().__init__()
        i, j = torch.triu_indices(n_atoms, n_atoms, 1)
        self.register_buffer("i", i); self.register_buffer("j", j)
        self.register_buffer("mu", torch.linspace(r_min, r_max, k))
        self.gamma = 1.0 / (2 * ((r_max - r_min) / k) ** 2)
        self.r_cut = r_cut
        self.dout = i.numel() * k

    def forward(self, X):
        d = (X[:, self.i] - X[:, self.j]).norm(dim=-1)
        env = b_quintic(d / self.r_cut)                    # C^2 envelope, 0 at r_cut
        return (torch.exp(-self.gamma * (d[..., None] - self.mu) ** 2) * env[..., None]).flatten(1)


class EnergyModel(nn.Module):
    def __init__(self, arm, n_atoms, cal, e_mu, e_sd):
        super().__init__()
        self.arm, self.n, self.cal = arm, n_atoms, cal
        self.e_mu, self.e_sd = e_mu, e_sd
        self.phi = MLP(3 * n_atoms) if arm != "dist" else None
        if arm in ("dist", "smooth"):
            self.df = DistFeat(n_atoms)
            self.psi = MLP(self.df.dout)
        if arm == "ecse":
            i, j = torch.meshgrid(torch.arange(n_atoms), torch.arange(n_atoms), indexing="ij")
            m = i != j
            self.register_buffer("pi", i[m]); self.register_buffer("pj", j[m])

        self.register_buffer("z_mu", torch.zeros(3 * n_atoms))
        self.register_buffer("z_sd", torch.ones(3 * n_atoms))

    @torch.no_grad()
    def fit_input_standardisation(self, X):
        """Fixed per-coordinate affine standardisation of the Cartesian MLP input,
        estimated on the training split in the arm's own representation (top-1 frame
        for frame arms, weighted frames for ECSE, isotropic for raw+augmentation).
        A fixed affine map: invariance, smoothness and units upstream are unchanged."""
        Xc = X - X.mean(1, keepdim=True)
        if self.arm == "raw_aug":
            self.z_mu.zero_(); self.z_sd.fill_(float(Xc.std()))
            return
        if self.arm == "dist":
            return
        if self.arm == "ecse":
            Z, w = self.ecse_frames(Xc)
            w = (w / w.sum(-1, keepdim=True))[..., None]
            mu = (w * Z).sum(1).mean(0)
            sd = ((w * (Z - mu) ** 2).sum(1).mean(0)).sqrt()
        else:
            lam, V = eigframe(Xc)
            s = v4_scores(Xc, V)
            Z = (Xc @ (V * V4[s.argmax(-1)][:, None, :])).flatten(1)
            mu, sd = Z.mean(0), Z.std(0)
        self.z_mu.copy_(mu); self.z_sd.copy_(sd.clamp_min(1e-3))

    def phi_in(self, Z):
        return self.phi((Z - self.z_mu) / self.z_sd)

    def forward(self, X, rot_aug=None, return_info=False):
        Xc = X - X.mean(1, keepdim=True)
        info = {}
        arm = self.arm
        if arm == "raw_aug":
            if rot_aug is not None:
                Xc = Xc @ rot_aug.transpose(1, 2)
            e = self.phi_in(Xc.flatten(1))
        elif arm == "dist":
            e = self.psi(self.df(Xc))
        elif arm == "ecse":
            e, w_ecse = self.ecse(Xc, return_weights=True)
            info["n_active"] = (w_ecse > 0).sum(-1).double()
            info["n_candidate_frames"] = torch.full((X.shape[0],), float(w_ecse.shape[-1]))
        else:
            lam, V = eigframe(Xc)
            s = v4_scores(Xc, V)
            info["gap_rel"] = gap_rel(lam)
            if arm in ("hard", "zerofade"):
                g = s.argmax(-1)
                R = V * V4[g][:, None, :]
                Z = Xc @ R
                if arm == "zerofade":
                    fade = mafw.zero_fade_factor(s, self.cal["t_zf"])
                    Z = Z * fade[:, None, None]
                    info["fade"] = fade
                e = self.phi_in(Z.flatten(1))
                info["n_active"] = torch.ones(X.shape[0])
            else:
                w = (mafw.sparsemax_weights(s, self.cal["t"]) if arm == "sparsemax"
                     else mafw.smooth_compact_weights(s, self.cal["t_sm"]))
                R = V[:, None] * V4[None, :, None, :]                       # (B,4,3,3)
                Z = (Xc[:, None] @ R).flatten(2)                            # (B,4,3N)
                e = (w * self.phi_in(Z)).sum(-1)
                info["n_active"] = (w > 0).sum(-1).double()
                info["weights"] = w
                if arm == "smooth":
                    beta = 1.0 - b_quintic(info["gap_rel"] / self.cal["t_eig"])
                    e = beta * e + (1 - beta) * self.psi(self.df(Xc))
                    info["beta"] = beta
        E = e * self.e_sd + self.e_mu
        return (E, info) if return_info else E

    def ecse_frames(self, Xc):
        a, b = Xc[:, self.pi], Xc[:, self.pj]                               # (B,P,3)
        na, nb = a.norm(dim=-1), b.norm(dim=-1)
        e1 = a / na.clamp_min(1e-9)[..., None]
        bp = b - (b * e1).sum(-1, keepdim=True) * e1
        sin = bp.norm(dim=-1) / nb.clamp_min(1e-9)
        e2 = bp / bp.norm(dim=-1).clamp_min(1e-12)[..., None]
        e3 = torch.cross(e1, e2, dim=-1)
        R = torch.stack([e1, e2, e3], -1)                                   # (B,P,3,3)
        # C^2 weights: zero when an atom is within 0.2 A of the centroid or the pair is
        # near-collinear (sin < 0.1); one when |r| >= 0.5 A and sin >= 0.3
        w = (1 - b_quintic((na - 0.2) / 0.3)) * (1 - b_quintic((nb - 0.2) / 0.3)) \
            * (1 - b_quintic((sin - 0.1) / 0.2))
        return (Xc[:, None] @ R).flatten(2), w

    def ecse(self, Xc, return_weights=False):
        Z, w = self.ecse_frames(Xc)
        e = (w * self.phi_in(Z)).sum(-1) / w.sum(-1).clamp_min(1e-12)
        return (e, w) if return_weights else e


def energy_forces(model, X, create_graph=False, **kw):
    X = X.detach().requires_grad_(True)
    out = model(X, **kw)
    E, info = out if isinstance(out, tuple) else (out, None)
    F, = torch.autograd.grad(E.sum(), X, create_graph=create_graph)
    return E, -F, info


def random_rotations(n, gen):
    q = torch.randn(n, 4, generator=gen)
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


# ---------------------------------------------------------------------------
# calibration (validation split only)
# ---------------------------------------------------------------------------

def calibrate(mol, target=1.35):
    path = os.path.join(OUT, f"{mol}_calibration.json")
    if os.path.exists(path):
        import json
        return json.load(open(path))
    data, _, _ = load(mol)
    X = data["val"][0]
    Xc = X - X.mean(1, keepdim=True)
    lam, V = eigframe(Xc)
    s = v4_scores(Xc, V)
    c_sp = mafw.calibrate_threshold("sparsemax", s, target)
    c_sm = mafw.calibrate_threshold("smooth", s, c_sp["achieved"])
    g = gap_rel(lam)
    cal = {"target_E_val_N": target, "t": c_sp["t"], "achieved_sparsemax": c_sp["achieved"],
           "t_sm": c_sm["t"], "achieved_smooth": c_sm["achieved"], "t_zf": c_sp["t"] / 2,
           "t_eig": float(torch.quantile(g, 0.10)),
           "t_eig_rule": "10% quantile of the val relative eigengap min(l1-l2,l2-l3)/tr",
           "gap_rel_val_quantiles": {str(q): float(torch.quantile(g, q)) for q in (0.01, 0.1, 0.5, 0.9)},
           "margin_val_quantiles": {str(q): float(torch.quantile(mafw.margin(s), q)) for q in (0.1, 0.5, 0.9)},
           "split": "val"}
    mafw.dump_json(cal, path)
    return cal


# ---------------------------------------------------------------------------
# training / evaluation
# ---------------------------------------------------------------------------

def train(mol, arm, seed, steps=10000, batch=32, lr=1e-3, rho=10.0):
    cal = calibrate(mol)
    data, z, split_hash = load(mol)
    Xtr, Ftr, Etr = data["train"]
    e_mu, e_sd = float(Etr.mean()), float(Etr.std())
    f_sd = float(Ftr.std())
    torch.manual_seed(seed)
    model = EnergyModel(arm, Xtr.shape[1], cal, e_mu, e_sd)
    model.fit_input_standardisation(Xtr)
    init_hash = mafw.state_hash(model)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gen = torch.Generator().manual_seed(10_000 + seed)
    order = torch.randint(0, Xtr.shape[0], (steps, batch), generator=gen)
    rgen = torch.Generator().manual_seed(20_000 + seed)
    t0, skipped, log = time.perf_counter(), 0, []
    for st in range(steps):
        idx = order[st]
        X, Fr, Er = Xtr[idx], Ftr[idx], Etr[idx]
        kw = {}
        if arm == "raw_aug":
            Q = random_rotations(batch, rgen)
            kw["rot_aug"] = Q
        E, F, _ = energy_forces(model, X, create_graph=True, **kw)
        if arm == "raw_aug":            # forces of the rotated copy, mapped back: consistent target
            pass
        loss = ((E - Er) / e_sd).square().mean() + rho * ((F - Fr) / f_sd).square().mean()
        if not torch.isfinite(loss):
            skipped += 1
            continue
        opt.zero_grad(); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        if not torch.isfinite(gn):
            skipped += 1; opt.zero_grad(); continue
        opt.step(); sched.step()
        if (st + 1) % 250 == 0:
            log.append({"step": st + 1, "loss": float(loss)})
    info = {"mol": mol, "arm": arm, "seed": seed, "steps": steps, "batch": batch, "lr": lr,
            "rho_force": rho, "skipped_nonfinite_steps": skipped, "train_seconds": time.perf_counter() - t0,
            "init_hash": init_hash, "final_hash": mafw.state_hash(model), "split_hashes": split_hash,
            "n_params": sum(p.numel() for p in model.parameters()), "loss_curve": log,
            "calibration": cal, "activation": "SiLU (no ReLU anywhere)", "units": "Angstrom / eV / amu"}
    return model, info


def evaluate(model, mol):
    data, _, _ = load(mol)
    X, Fr, Er = data["test"]
    Es, Fs, infos = [], [], []
    for a in range(0, X.shape[0], 200):
        E, F, info = energy_forces(model, X[a:a + 200], return_info=True)
        Es.append(E.detach()); Fs.append(F.detach())
        infos.append({k: v.detach() for k, v in (info or {}).items() if k != "weights"})
    E, F = torch.cat(Es), torch.cat(Fs)
    out = {"energy_mae_meV": float((E - Er).abs().mean() * 1000),
           "force_mae_meV_per_A": float((F - Fr).abs().mean() * 1000),
           "force_rmse_meV_per_A": float((F - Fr).square().mean().sqrt() * 1000)}
    if infos and infos[0]:
        cat = {k: torch.cat([i[k] for i in infos]) for k in infos[0]}
        if "n_active" in cat:
            out["mean_n_eval_test"] = float(cat["n_active"].mean())
        if "n_candidate_frames" in cat:
            out["n_candidate_frames_test"] = float(cat["n_candidate_frames"].mean())
        if "fade" in cat:
            dead = cat["fade"] == 0
            out["zero_collar_fraction"] = float(dead.double().mean())
            fe = (F - Fr).abs().mean((1, 2))
            out["force_mae_in_collar_meV_per_A"] = float(fe[dead].mean() * 1000) if dead.any() else None
            out["force_norm_in_collar"] = float(F[dead].norm(dim=-1).mean()) if dead.any() else None
        if "beta" in cat:
            out["eigengap_fallback_active_fraction"] = float((cat["beta"] < 1).double().mean())
    return out


def run_train(mol, arms, seeds):
    for seed in seeds:
        for arm in arms:
            lg = os.path.join(OUT, "train", f"{mol}_{arm}_seed{seed}.json")
            if os.path.exists(lg):
                print("skip", lg); continue
            model, info = train(mol, arm, seed)
            os.makedirs(os.path.join(CK, mol), exist_ok=True)
            torch.save(model.state_dict(), os.path.join(CK, mol, f"{arm}_seed{seed}.pth"))
            info["test"] = evaluate(model, mol)
            info["equivariance"] = equivariance_check(model, mol)
            mafw.dump_json(info, lg)
            print(mol, arm, seed, f"{info['train_seconds']:.0f}s", info["test"], flush=True)


def load_model(mol, arm, seed):
    cal = calibrate(mol)
    data, _, _ = load(mol)
    Etr = data["train"][2]
    m = EnergyModel(arm, data["train"][0].shape[1], cal, float(Etr.mean()), float(Etr.std()))
    m.load_state_dict(torch.load(os.path.join(CK, mol, f"{arm}_seed{seed}.pth")))
    return m


# ---------------------------------------------------------------------------
# Gate G5
# ---------------------------------------------------------------------------

def equivariance_check(model, mol, n=200):
    data, _, _ = load(mol)
    X = data["test"][0][:n]
    Q = random_rotations(n, torch.Generator().manual_seed(77))
    E0, F0, _ = energy_forces(model, X)
    E1, F1, _ = energy_forces(model, X @ Q.transpose(1, 2))
    fe = (F1 - F0 @ Q.transpose(1, 2)).norm(dim=-1).max(-1).values / F0.norm(dim=-1).max(-1).values.clamp_min(1e-12)
    return {"max_rel_force_err": float(fe.max()), "median_rel_force_err": float(fe.median()),
            "max_abs_energy_err_eV": float((E1 - E0).detach().abs().max())}


def continuity_probe(model, X0, direction, s_grid):
    """Forces along X0 + s*direction; returns forces, weights' support sizes."""
    Fs, ns, gs = [], [], []
    for s in s_grid:
        X = (X0 + s * direction)[None]
        E, F, info = energy_forces(model, X, return_info=True)
        Fs.append(F[0].detach()); ns.append(float(info.get("n_active", torch.zeros(1))[0]))
        gs.append(float(info["gap_rel"][0]) if "gap_rel" in info else float("nan"))
    return torch.stack(Fs), ns, gs


def kabsch_align(Xc, ref):
    """Optimally rotate each centred configuration onto ref (proper rotations)."""
    H = Xc.transpose(1, 2) @ ref
    U, _, Vt = torch.linalg.svd(H)
    d = torch.sign(torch.linalg.det(U @ Vt))
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    return Xc @ (U @ D @ Vt)


def frame_diagnostics(mol):
    """Eigenframe consistency: spread of canonical coordinates vs the intrinsic
    (Kabsch-aligned) vibrational spread.  A canonical spread far above the aligned
    spread means the PCA+V4 frame jumps between configurations."""
    cal = calibrate(mol)
    data, _, _ = load(mol)
    Xt = data["train"][0]
    Xc = Xt - Xt.mean(1, keepdim=True)
    lam, V = eigframe(Xc)
    s = v4_scores(Xc, V)
    g = s.argmax(-1)
    Z = Xc @ (V * V4[g][:, None, :])
    A = kabsch_align(Xc, Xc[0])
    for _ in range(3):                                      # iterate to the mean structure
        A = kabsch_align(Xc, A.mean(0))
    Xte, Fte, Ete = data["test"]
    return {"zero_force_baseline_force_mae_meV_per_A": float(Fte.abs().mean() * 1000),
            "constant_energy_baseline_energy_mae_meV": float((Ete - data["train"][2].mean()).abs().mean() * 1000),
            "v4_choice_histogram": torch.bincount(g, minlength=4).tolist(),
            "canonical_coord_std_median_A": float(Z.flatten(1).std(0).median()),
            "kabsch_aligned_coord_std_median_A": float(A.flatten(1).std(0).median()),
            "lab_frame_coord_std_median_A": float(Xc.flatten(1).std(0).median()),
            "gap_rel_quantiles": {str(q): float(torch.quantile(gap_rel(lam), q)) for q in (0.01, 0.1, 0.5)},
            "frac_gap_below_t_eig": float((gap_rel(lam) < cal["t_eig"]).double().mean()),
            "frac_margin_below_t": float((mafw.margin(s) < cal["t"]).double().mean())}


def gates(mol):
    """G5: smooth activations, Angstrom coordinates, F(XR^T)=F(X)R^T, force continuity
    across V4 support transitions away from Sigma_eig (sparsemax: jumps; smooth: continuous)."""
    out = {"mol": mol, "activations": "SiLU only", "coordinates": "physical Angstrom (scale "
           "normalised only inside the dimensionless third-moment scores)", "equivariance": {},
           "transition_continuity": {}}
    for arm in ARMS:
        try:
            m = load_model(mol, arm, 0)
        except FileNotFoundError:
            continue
        out["equivariance"][arm] = equivariance_check(m, mol)
    cal = calibrate(mol)
    data, _, _ = load(mol)
    X = data["test"][0]
    for arm in ("sparsemax", "smooth"):
        try:
            m = load_model(mol, arm, 0)
        except FileNotFoundError:
            continue
        # find a configuration and a straight path crossing a support boundary of the
        # V4 weights, away from the eigengap singular set
        res = []
        gen = torch.Generator().manual_seed(1)
        for trial in range(1500):
            i = int(torch.randint(0, X.shape[0], (1,), generator=gen))
            d = torch.randn(X.shape[1:], generator=gen); d = d / d.norm()
            sg = torch.linspace(-0.05, 0.05, 501)
            F, ns, gs = continuity_probe(m, X[i], d, sg)
            ch = [k for k in range(1, len(ns)) if ns[k] != ns[k - 1]]
            if not ch or min(gs) < 3 * cal["t_eig"]:
                continue
            k = ch[0]
            # bisect the support boundary along the path to ~1e-13 A
            lo, hi, n_lo = float(sg[k - 1]), float(sg[k]), ns[k - 1]
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                _, nm, _ = continuity_probe(m, X[i], d, [mid])
                if nm[0] == n_lo:
                    lo = mid
                else:
                    hi = mid
            s_star = 0.5 * (lo + hi)
            jumps = {}
            for h in (1e-4, 1e-5, 1e-6, 1e-7, 1e-9):
                Fa, _, _ = continuity_probe(m, X[i], d, [s_star - h, s_star + h])
                jumps[str(h)] = float((Fa[1] - Fa[0]).norm(dim=-1).max())
            res.append({"config": i, "s_star": s_star, "n_before_after": [ns[k - 1], ns[k]],
                        "min_gap_rel_on_path": min(gs), "force_jump_vs_halfwidth_eV_per_A": jumps})
            if len(res) >= 10:
                break
        out["transition_continuity"][arm] = res
    # summarise: smooth jumps must shrink ~linearly in h; sparsemax jumps may stay O(1)
    summ = {}
    for arm, rs in out["transition_continuity"].items():
        if rs:
            j7 = [r["force_jump_vs_halfwidth_eV_per_A"]["1e-09"] for r in rs]
            j4 = [r["force_jump_vs_halfwidth_eV_per_A"]["0.0001"] for r in rs]
            summ[arm] = {"n_transitions": len(rs), "median_jump_h=1e-4": float(np.median(j4)),
                         "median_jump_h=1e-9": float(np.median(j7)), "max_jump_h=1e-9": float(np.max(j7)),
                         "min_jump_h=1e-9": float(np.min(j7))}
    out["transition_summary"] = summ
    out["frame_diagnostics_train"] = frame_diagnostics(mol)
    eq_ok = all(v["max_rel_force_err"] < 1e-8 for a, v in out["equivariance"].items() if a != "raw_aug")
    out["G5"] = {"exact_equivariance_all_invariant_arms(<1e-8 rel)": eq_ok,
                 "smooth_forces_continuous_at_transitions": bool(summ.get("smooth", {}).get("max_jump_h=1e-9", 1) < 1e-5),
                 "sparsemax_force_jumps_persist_as_h_to_0": bool(summ.get("sparsemax", {}).get("median_jump_h=1e-9", 0) > 1e-3),
                 "note": "raw_aug is only approximately equivariant and is reported, not gated"}
    mafw.dump_json(out, os.path.join(OUT, f"{mol}_gates.json"))
    print(out["G5"], summ)


# ---------------------------------------------------------------------------
# NVE
# ---------------------------------------------------------------------------

def nve(mol, arm, seed, dt_fs, n_steps, n_ic=5, temps=(100.0, 300.0)):
    m = load_model(mol, arm, seed)
    cal = calibrate(mol)
    data, z, _ = load(mol)
    X0 = data["test"][0][:n_ic]
    mass = torch.tensor([MASS[int(a)] for a in z])
    X = X0.repeat(len(temps), 1, 1).clone()
    T = torch.tensor(temps).repeat_interleave(n_ic)
    g = torch.Generator().manual_seed(500 + seed)
    V = torch.randn(X.shape, generator=g) * (KB * T[:, None, None] / mass[None, :, None]).sqrt()
    V = V - (mass[None, :, None] * V).sum(1, keepdim=True) / mass.sum()
    dt = dt_fs / TAU0_FS
    E, F, info = energy_forces(m, X, return_info=True)
    Etot = [(E + 0.5 * (mass[None, :, None] * V ** 2).sum((1, 2))).detach()]
    nact, gaps, alive = [], [], torch.ones(X.shape[0], dtype=torch.bool)
    alive_hist, trans_steps = [], []
    supp_prev = info["weights"] > 0 if info and "weights" in info else None
    explode_step = torch.full((X.shape[0],), float(n_steps))
    for st in range(n_steps):
        A = F / mass[None, :, None]
        X = (X + V * dt + 0.5 * A * dt ** 2).detach()
        E, F, info = energy_forces(m, X, return_info=True)
        V = (V + 0.5 * (A + F / mass[None, :, None]) * dt).detach()
        et = (E + 0.5 * (mass[None, :, None] * V ** 2).sum((1, 2))).detach()
        bad = ~torch.isfinite(et) | ((et - Etot[0]).abs() > 10.0)
        explode_step = torch.where(alive & bad, torch.tensor(float(st + 1)), explode_step)
        alive &= ~bad
        alive_hist.append(alive.clone())
        Etot.append(torch.where(alive, et, torch.full_like(et, float("nan"))))
        if info:
            if "n_active" in info:
                nact.append(info["n_active"].detach())
            if "gap_rel" in info:
                gaps.append(info["gap_rel"].detach())
            if "weights" in info:
                sp = info["weights"] > 0
                trans_steps.append((sp != supp_prev).any(-1))
                supp_prev = sp
    Et = torch.stack(Etot)                                     # (steps+1, traj)
    steps_05 = min(int(round(500.0 / dt_fs)), n_steps)
    dE = (Et - Et[0]).abs()
    step_dE = torch.nan_to_num((Et[1:] - Et[:-1]).abs(), nan=0.0)
    res = {"mol": mol, "arm": arm, "seed": seed, "dt_fs": dt_fs, "n_steps": n_steps,
           "physical_ps": dt_fs * n_steps / 1000, "temps_K": list(temps), "n_ic": n_ic,
           "exploded_frac": float((~alive).double().mean()),
           "abs_drift_end_eV_median": float(torch.nanmedian(dE[-1])),
           "abs_drift_0.5ps_eV_median": float(torch.nanmedian(dE[steps_05])),
           "max_abs_dev_eV_median": float(torch.nanmedian(torch.nan_to_num(dE, nan=-1).max(0).values)),
           "per_traj_drift_end_eV": dE[-1].tolist()}
    AL = torch.stack(alive_hist)                                # (steps, traj) alive after step
    res["time_to_explosion_ps_median"] = float(explode_step.median() * dt_fs / 1000)
    res["alive_step_frac"] = float(AL.double().mean())
    if nact:
        Na = torch.stack(nact)
        multi = (Na > 1) & AL
        single = (Na == 1) & AL
        res["multi_branch_step_frac"] = float(multi.sum() / AL.sum().clamp_min(1))
        if trans_steps:
            Tr = torch.stack(trans_steps) & AL
            res["support_transitions_per_traj_mean"] = float(Tr.double().sum(0).mean())
        res["mean_step_|dE|_multi_branch"] = float(step_dE[multi].mean()) if multi.any() else None
        res["mean_step_|dE|_single_frame"] = float(step_dE[single].mean()) if single.any() else None
    if gaps:
        G = torch.stack(gaps)
        res["eigengap_near_degenerate_visit_frac"] = float(((G < cal["t_eig"]) & AL).sum() / AL.sum().clamp_min(1))
        res["min_gap_rel_alive"] = float(torch.where(AL, G, torch.full_like(G, float("inf"))).min())
    return res


def run_nve(mol, arms, seeds):
    path = os.path.join(OUT, f"{mol}_nve.json")
    import json
    allres = json.load(open(path)) if os.path.exists(path) else {}
    for seed in seeds:
        for arm in arms:
            for dt, n in ((0.25, 8000), (0.5, 4000), (1.0, 2000)):
                key = f"{arm}/seed{seed}/dt={dt}"
                if key in allres:
                    continue
                t0 = time.perf_counter()
                allres[key] = nve(mol, arm, seed, dt, n)
                allres[key]["seconds"] = time.perf_counter() - t0
                print(key, {k: allres[key][k] for k in ("exploded_frac", "abs_drift_end_eV_median")},
                      f"{allres[key]['seconds']:.0f}s", flush=True)
                mafw.dump_json(allres, path)


def run_reeval(mol, arms, seeds):
    """Refresh test metrics (including ecse mean_n_eval_test) from saved checkpoints without retraining."""
    import json
    for seed in seeds:
        for arm in arms:
            lg = os.path.join(OUT, "train", f"{mol}_{arm}_seed{seed}.json")
            if not os.path.exists(lg):
                print("missing log", lg); continue
            model = load_model(mol, arm, seed)
            info = json.load(open(lg))
            info["test"] = evaluate(model, mol)
            mafw.dump_json(info, lg)
            print("reeval", mol, arm, seed, info["test"], flush=True)


if __name__ == "__main__":
    cmd, mol = sys.argv[1], sys.argv[2]
    if cmd == "calibrate":
        print(calibrate(mol))
    elif cmd == "train":
        run_train(mol, sys.argv[3].split(","), [int(s) for s in sys.argv[4].split(",")])
    elif cmd == "reeval":
        run_reeval(mol, sys.argv[3].split(","), [int(s) for s in sys.argv[4].split(",")])
    elif cmd == "gates":
        gates(mol)
    elif cmd == "nve":
        run_nve(mol, sys.argv[3].split(","), [int(s) for s in sys.argv[4].split(",")])
