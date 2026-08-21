"""Symmetric group S_n acting by permuting the N rows of a point cloud.

Elements are index tensors ``perm`` of shape ``(B, n)`` where ``perm[b, i] = j``
means output row ``i`` is taken from input row ``j`` (left action ``(g.x)_i = x_{g(i)}``).
"""
from __future__ import annotations

import itertools

import torch

from .base import Group


class Permutation(Group):
    point_dim = -1  # any feature dimension is allowed

    def __init__(self, n: int, metric: str = "cayley"):
        assert n >= 1
        self.n = n
        self.name = f"S{n}"
        assert metric in ("cayley", "hamming", "kendall")
        self.metric = metric
        self.has_dense_grid = n <= 7  # n! enumeration only for small n

    def identity(self, batch=1, device=None, dtype=torch.float32):
        return torch.arange(self.n, device=device).unsqueeze(0).expand(batch, self.n).clone()

    def sample(self, batch, device=None, dtype=torch.float32, generator=None):
        # argsort of uniform noise gives a uniform permutation.
        noise = torch.rand(batch, self.n, device=device, generator=generator)
        return torch.argsort(noise, dim=-1)

    def compose(self, g, h):
        # Chosen so the gather-based action ``act(g,x)[i]=x[g[i]]`` is a genuine
        # LEFT action: g.(h.x) == compose(g,h).x.  (This makes compose the
        # function composition h o g in index terms.)
        return torch.gather(h, 1, g)

    def inverse(self, g):
        return torch.argsort(g, dim=-1)

    def act(self, g, x):
        # x: (B, N, D) with N == n; permute rows: out[b,i] = x[b, g[b,i]]
        B, N, D = x.shape
        idx = g.unsqueeze(-1).expand(B, N, D)
        return torch.gather(x, 1, idx)

    def distance(self, g, h):
        if self.metric == "hamming":
            return (g != h).float().mean(dim=-1)
        if self.metric == "kendall":
            return self._kendall(g, h)
        return self._cayley(g, h)

    def _cayley(self, g, h):
        # number of transpositions = n - (#cycles of g h^{-1}), normalised by (n-1)
        rel = self.compose(g, self.inverse(h))  # (B, n)
        B = rel.shape[0]
        out = torch.empty(B, device=g.device)
        rel_cpu = rel.cpu()
        for b in range(B):
            perm = rel_cpu[b].tolist()
            seen = [False] * self.n
            cycles = 0
            for start in range(self.n):
                if not seen[start]:
                    cycles += 1
                    j = start
                    while not seen[j]:
                        seen[j] = True
                        j = perm[j]
            out[b] = (self.n - cycles) / max(self.n - 1, 1)
        return out

    def _kendall(self, g, h):
        # fraction of discordant pairs between the orderings induced by g and h
        rel = self.compose(g, self.inverse(h))
        B = rel.shape[0]
        out = torch.empty(B, device=g.device)
        total = self.n * (self.n - 1) / 2
        for b in range(B):
            p = rel[b]
            disc = 0
            for i in range(self.n):
                for j in range(i + 1, self.n):
                    if p[i] > p[j]:
                        disc += 1
            out[b] = disc / max(total, 1)
        return out

    def grid(self, n=None, device=None, dtype=torch.float32):
        if not self.has_dense_grid:
            raise NotImplementedError(f"{self.name}: n! too large for a dense grid")
        perms = list(itertools.permutations(range(self.n)))
        return torch.tensor(perms, device=device, dtype=torch.long)

    def validate(self, g, tol=1e-4):
        # each row must be a permutation of 0..n-1
        srt, _ = torch.sort(g, dim=-1)
        ref = torch.arange(self.n, device=g.device).unsqueeze(0)
        return (srt == ref).all(dim=-1)
