"""Local sensitivity at three levels (plan: "Sensitivity must be measured at
three levels").

1. random finite differences  -> ``random_sensitivity``  (NOT a global Lipschitz)
2. Jacobian spectral norm      -> ``jacobian_sensitivity`` (JVP/VJP power iter)
3. projected adversarial       -> ``adversarial_sensitivity`` (multi-restart PGD)

All estimate the *local* sensitivity ``L_r(f; x)`` (Def. 2.20).  Random finite
differences alone must never be reported as a global Lipschitz estimate; the
returned dicts are explicitly labelled ``"local"``.
"""
from __future__ import annotations

import torch


@torch.no_grad()
def random_sensitivity(canon_fn, x: torch.Tensor, r: float = 1e-2,
                       num_samples: int = 16,
                       generator: torch.Generator | None = None) -> dict:
    """Random finite-difference estimate of ``L_r(f; x)`` (local, lower bound)."""
    c0 = canon_fn(x)
    B = x.shape[0]
    worst = torch.zeros(B, device=x.device)
    for _ in range(num_samples):
        noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
        flat = noise.reshape(B, -1)
        flat = flat / (flat.norm(dim=1, keepdim=True) + 1e-12) * r
        delta = flat.reshape_as(x)
        c = canon_fn(x + delta)
        num = (c - c0).reshape(B, -1).norm(dim=1)
        worst = torch.maximum(worst, num / r)
    return {"per_example": worst, "mean": float(worst.mean()),
            "max": float(worst.max()), "radius": r, "kind": "local"}


def jacobian_sensitivity(canon_fn, x: torch.Tensor, iters: int = 8,
                         generator: torch.Generator | None = None) -> dict:
    """Spectral norm of ``df/dx`` at ``x`` via power iteration on ``J^T J``.

    Uses one JVP (forward) followed by one VJP (backward) per iteration.  Returns
    the per-example largest singular value estimate.
    """
    B = x.shape[0]
    x = x.detach().requires_grad_(True)
    v = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    v = v / (v.reshape(B, -1).norm(dim=1).view(B, *([1] * (x.dim() - 1))) + 1e-12)

    sigma = torch.zeros(B, device=x.device)
    for _ in range(iters):
        with torch.enable_grad():
            y = canon_fn(x)
            # forward-over-reverse JVP: Jv = d(J^T u)/du . v
            u = torch.zeros_like(y, requires_grad=True)
            (grad_x,) = torch.autograd.grad(y, x, grad_outputs=u, create_graph=True)
            (Jv,) = torch.autograd.grad(grad_x, u, grad_outputs=v, retain_graph=True)
            # VJP: J^T (Jv)
            (JtJv,) = torch.autograd.grad(y, x, grad_outputs=Jv.detach())
        Jv = torch.nan_to_num(Jv.detach()); JtJv = torch.nan_to_num(JtJv.detach())
        sigma = Jv.reshape(B, -1).norm(dim=1)                  # ||J v|| -> sigma_max
        norm = JtJv.reshape(B, -1).norm(dim=1)
        v = JtJv / (norm.view(B, *([1] * (x.dim() - 1))) + 1e-12)
    return {"per_example": sigma.detach(), "mean": float(sigma.mean()),
            "max": float(sigma.max()), "kind": "jacobian_spectral"}


def adversarial_sensitivity(canon_fn, x: torch.Tensor, r: float = 1e-2,
                            steps: int = 30, restarts: int = 3, lr: float = None,
                            generator: torch.Generator | None = None) -> dict:
    """Projected-gradient search for the worst perturbation of norm ``<= r``.

    Maximises ``||f(x + delta) - f(x)|| / r`` with ``restarts`` random inits;
    returns the best (largest) ratio per example.
    """
    B = x.shape[0]
    lr = lr if lr is not None else r / 4
    with torch.no_grad():
        c0 = canon_fn(x)
    best = torch.zeros(B, device=x.device)
    for _ in range(restarts):
        d0 = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
        d0 = _project_ball(d0, r)
        delta = d0.clone().detach().requires_grad_(True)
        for _ in range(steps):
            c = canon_fn(x + delta)
            obj = (c - c0).reshape(B, -1).norm(dim=1)
            grad = torch.autograd.grad(obj.sum(), delta)[0]
            # degenerate eigenvalues (e.g. PCA at repeated axes) NaN the backward
            # for those examples; zero their step so finite examples still update.
            grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
            with torch.no_grad():
                gnorm = grad.reshape(B, -1).norm(dim=1).view(B, *([1] * (x.dim() - 1)))
                delta = delta + lr * grad / (gnorm + 1e-12)
                delta = _project_ball(delta, r)
            delta = delta.detach().requires_grad_(True)
        with torch.no_grad():
            c = canon_fn(x + delta)
            ratio = (c - c0).reshape(B, -1).norm(dim=1) / r
            best = torch.maximum(best, ratio)
    return {"per_example": best, "mean": float(best.mean()),
            "max": float(best.max()), "radius": r, "kind": "adversarial_local"}


@torch.no_grad()
def robust_object_sensitivity(canon_fn, x: torch.Tensor, r: float = 1e-2,
                              restarts: int = 12,
                              generator: torch.Generator | None = None) -> dict:
    """Gradient-free adversarial local sensitivity of the canonical *object*.

    A unified sensitivity usable by ALL method types (differentiable or not,
    deterministic or grid-based): the worst ``d(c(x+delta), c(x))/r`` over
    ``restarts`` random perturbations of norm ``r``.  This is the Dirac-embedding
    Wasserstein sensitivity in object space, comparable across methods.
    """
    B = x.shape[0]
    c0 = canon_fn(x)
    best = torch.zeros(B, device=x.device)
    for _ in range(restarts):
        noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
        delta = _project_ball(noise, r)
        c = canon_fn(x + delta)
        ratio = (c - c0).reshape(B, -1).norm(dim=1) / r
        best = torch.maximum(best, torch.nan_to_num(ratio))
    return {"per_example": best, "mean": float(best.mean()),
            "max": float(best.max()), "radius": r, "restarts": restarts,
            "kind": "robust_object_local"}


def _project_ball(delta: torch.Tensor, r: float) -> torch.Tensor:
    B = delta.shape[0]
    flat = delta.reshape(B, -1)
    norm = flat.norm(dim=1, keepdim=True)
    factor = torch.clamp(r / (norm + 1e-12), max=1.0)
    return (flat * factor).reshape_as(delta)
