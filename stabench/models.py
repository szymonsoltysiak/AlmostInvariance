"""Small backbones for the real-data downstream tasks (plan §2, §13).

Design constraints, both deliberate:

**The coordinate backbone must NOT be rotation-invariant.**  The whole point of
the molecular experiment is that the canonicalizer is what supplies invariance,
so the network it feeds must be sensitive to orientation.  A backbone built on
interatomic distances would be invariant by construction and would make every
canonicalization method look identical -- it would measure nothing.

**Everything is small.**  Another job holds 44 GB of the 48 GB GPU, so these are
sized to run in well under 4.5 GB.  That is adequate because every claim here is
about *relative* behaviour across symmetry methods near a singular set, not
about absolute state-of-the-art accuracy.  Sizes are constructor arguments so
headline numbers can be regenerated at larger scale unchanged.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AtomEmbedding(nn.Module):
    """Embedding table over atomic number (0..99)."""

    def __init__(self, dim: int = 32, max_z: int = 100):
        super().__init__()
        self.emb = nn.Embedding(max_z, dim)

    def forward(self, z):
        return self.emb(z.clamp(0, self.emb.num_embeddings - 1))


class CoordinateEnergyModel(nn.Module):
    """Permutation-invariant, **rotation-sensitive** energy model.

    ``phi`` acts per atom on ``[embed(Z_i), x_i, y_i, z_i]``, the result is
    sum-pooled over atoms, and ``rho`` maps the pooled vector to a scalar energy.
    Sum pooling makes it exactly permutation-invariant and size-extensive (the
    right inductive bias for an energy), while the raw coordinates make it
    orientation-sensitive -- which is precisely what the canonicalizer is there
    to fix.
    """

    def __init__(self, hidden: int = 128, emb_dim: int = 32, depth: int = 3):
        super().__init__()
        self.embed = AtomEmbedding(emb_dim)
        layers, d = [], emb_dim + 3
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        self.phi = nn.Sequential(*layers)
        self.rho = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, x, z):
        """``x`` (B,n,3) coordinates, ``z`` (n,) atomic numbers -> ``(B,)`` energy."""
        B, n, _ = x.shape
        e = self.embed(z).unsqueeze(0).expand(B, n, -1)
        h = self.phi(torch.cat([e, x], dim=-1))
        return self.rho(h.sum(dim=1)).squeeze(-1)


class CoordinateInteractionModel(nn.Module):
    """Rotation-sensitive energy model **with** interatomic interactions.

    :class:`CoordinateEnergyModel` sums independent per-atom terms
    ``E = sum_i phi(z_i, x_i)``, so the force on atom ``i`` depends only on
    atom ``i``'s own position: it cannot represent an interatomic force at all.
    Trained on SPICE it never beat the "predict zero forces" baseline, which was
    a property of the architecture rather than anything about canonicalization.

    This model instead sums over **pairs**, on the raw coordinate *difference*
    ``x_i - x_j``::

        E = 1/2 sum_{i != j} psi(embed(z_i), embed(z_j), x_i - x_j)

    Using the difference vector rather than its norm is the whole point: the
    model can represent interactions (so forces are learnable) while remaining
    orientation-sensitive (so the canonicalizer is what must supply invariance).

    It is deliberately the exact counterpart of :class:`InvariantEnergyModel`:
    the only difference between the two is whether the pair feature is the
    vector ``x_i - x_j`` or its length ``|x_i - x_j|``.  That makes the
    comparison between "canonicalize, then learn" and "build the invariance in"
    a controlled one.
    """

    def __init__(self, hidden: int = 96, emb_dim: int = 24, cutoff: float = 6.0):
        super().__init__()
        self.embed = AtomEmbedding(emb_dim)
        self.cutoff = cutoff
        self.pair = nn.Sequential(
            nn.Linear(2 * emb_dim + 4, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1))

    def forward(self, x, z):
        B, n, _ = x.shape
        diff = x.unsqueeze(2) - x.unsqueeze(1)                 # (B,n,n,3)
        d2 = (diff ** 2).sum(-1, keepdim=True)
        d = torch.sqrt(d2 + 1e-12)
        e = self.embed(z)
        ei = e.view(1, n, 1, -1).expand(B, n, n, -1)
        ej = e.view(1, 1, n, -1).expand(B, n, n, -1)
        feat = torch.cat([ei, ej, diff, d], dim=-1)
        mask = (d.squeeze(-1) < self.cutoff).float()
        mask = mask * (1 - torch.eye(n, device=x.device)).unsqueeze(0)
        env = 0.5 * (torch.cos(torch.pi * d.squeeze(-1).clamp(max=self.cutoff)
                               / self.cutoff) + 1.0)
        out = self.pair(feat).squeeze(-1) * mask * env
        return 0.5 * out.sum(dim=(1, 2))


class InvariantEnergyModel(nn.Module):
    """E(3)-invariant energy model on interatomic distances (plan §2H).

    A pair MLP on ``[embed(Z_i), embed(Z_j), rbf(|r_ij|)]`` summed over pairs.
    Invariance to rotation, reflection and translation is exact by construction,
    so there is no canonicalization decision anywhere and nothing that can tear.
    Deliberately not tuned beyond what a credible comparison needs (§2H).
    """

    def __init__(self, hidden: int = 96, emb_dim: int = 24, n_rbf: int = 24,
                 cutoff: float = 6.0):
        super().__init__()
        self.embed = AtomEmbedding(emb_dim)
        self.cutoff = cutoff
        self.register_buffer("centers", torch.linspace(0.0, cutoff, n_rbf))
        self.width = float(cutoff / n_rbf)
        self.pair = nn.Sequential(
            nn.Linear(2 * emb_dim + n_rbf, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1))

    @staticmethod
    def _pairwise_dist(x):
        """Pairwise distances with a working **double** backward.

        ``torch.cdist`` has no second derivative implemented, and forces are
        trained through ``create_graph=True``, so using it here would make the
        invariant baseline the only method that cannot be trained on forces --
        an artefact of the implementation rather than of the science.  The
        explicit form differentiates twice, and the ``eps`` inside the square
        root keeps the gradient finite at zero separation (the diagonal).
        """
        sq = (x * x).sum(-1)
        prod = x @ x.transpose(-1, -2)
        d2 = (sq.unsqueeze(-1) + sq.unsqueeze(-2) - 2 * prod).clamp_min(0.0)
        return torch.sqrt(d2 + 1e-12)

    def forward(self, x, z):
        B, n, _ = x.shape
        d = self._pairwise_dist(x) + 1e-9                  # (B,n,n)
        rbf = torch.exp(-((d.unsqueeze(-1) - self.centers) ** 2) / (2 * self.width ** 2))
        e = self.embed(z)                                   # (n,emb)
        ei = e.view(1, n, 1, -1).expand(B, n, n, -1)
        ej = e.view(1, 1, n, -1).expand(B, n, n, -1)
        feat = torch.cat([ei, ej, rbf], dim=-1)
        # smooth cosine cutoff, and drop self-pairs
        mask = (d < self.cutoff).float()
        mask = mask * (1 - torch.eye(n, device=x.device)).unsqueeze(0)
        env = 0.5 * (torch.cos(torch.pi * d.clamp(max=self.cutoff) / self.cutoff) + 1.0)
        out = self.pair(feat).squeeze(-1) * mask * env
        return 0.5 * out.sum(dim=(1, 2))                    # halve double counting


class PointEncoder(nn.Module):
    """Small rotation-sensitive point-cloud encoder for LiDAR retrieval (A4).

    Same shape of inductive bias as :class:`CoordinateEnergyModel`: per-point MLP
    plus a symmetric pool, so it is permutation-invariant over points and
    sensitive to yaw.  Max pooling (rather than sum) suits a shape-identity
    embedding, where the extremal points carry the silhouette.
    """

    def __init__(self, out_dim: int = 64, hidden: int = 128, depth: int = 3):
        super().__init__()
        layers, d = [], 3
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        self.phi = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(),
                                  nn.Linear(hidden, out_dim))

    def forward(self, x):
        h = self.phi(x).max(dim=1).values
        return self.head(h)


class InvariantPointEncoder(nn.Module):
    """Yaw-invariant point encoder (the architectural alternative, §2H).

    Represents each point by quantities a yaw rotation cannot change -- horizontal
    radius, height, and horizontal-radius/height interactions -- then pools.
    Invariance is exact, and no pose is ever chosen.  The cost is that genuinely
    directional information is discarded, which is exactly the trade the Pareto
    comparison is meant to expose.
    """

    def __init__(self, out_dim: int = 64, hidden: int = 128, depth: int = 3):
        super().__init__()
        layers, d = [], 3
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        self.phi = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(),
                                  nn.Linear(hidden, out_dim))

    def forward(self, x):
        r = x[..., :2].norm(dim=-1, keepdim=True)
        zc = x[..., 2:3]
        feat = torch.cat([r, zc, r * zc], dim=-1)
        h = self.phi(feat).max(dim=1).values
        return self.head(h)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class SmallCNN(nn.Module):
    """Small rotation-SENSITIVE CNN for image patches (plan §18).

    Deliberately an ordinary conv net, and deliberately **without** a global
    spatial pool before the classifier.  Global average pooling is invariant to
    any permutation of spatial positions, rotations included, so a net that ends
    in it is already almost rotation invariant on its own -- measured, a
    globally-pooled version of this backbone changed its logits by only 4e-4
    under a quarter turn.  Canonicalization would then have nothing left to fix
    and every method would score identically, exactly the failure mode that made
    the first molecular backbone useless.  Flattening the final feature map
    instead keeps the spatial layout, so the network really does depend on
    orientation and the canonicalizer is what must supply invariance.
    """

    def __init__(self, n_classes: int = 2, width: int = 32, in_ch: int = 3,
                 n_blocks: int = 4, in_size: int = 96):
        super().__init__()
        layers, c = [], in_ch
        for i in range(n_blocks):
            w = width * (2 ** min(i, 2))
            layers += [nn.Conv2d(c, w, 3, padding=1), nn.BatchNorm2d(w),
                       nn.SiLU(), nn.MaxPool2d(2)]
            c = w
        self.features = nn.Sequential(*layers)
        spatial = in_size // (2 ** n_blocks)
        self.embed_dim = c * spatial * spatial
        self.head = nn.Sequential(nn.Flatten(),
                                  nn.Linear(self.embed_dim, 128), nn.SiLU(),
                                  nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.features(x))

    def embed(self, x):
        return self.features(x).flatten(1)


class C4InvariantCNN(nn.Module):
    """Exactly ``C4``-invariant CNN by group pooling (plan §2H).

    Runs the same convolutional stack on all four quarter-turn rotations of the
    input and pools over the group.  Because a quarter turn is an exact pixel
    permutation, the invariance is exact rather than approximate -- unlike a
    continuous-rotation scheme, where interpolation would leave a floor.

    No pose is ever chosen, so there is nothing to tear.  The cost is 4x compute
    and the loss of any genuinely orientation-dependent signal.  Not tuned
    beyond what a credible comparison needs (§2H).
    """

    def __init__(self, n_classes: int = 2, width: int = 32, in_ch: int = 3,
                 n_blocks: int = 4, pool: str = "mean", in_size: int = 96):
        super().__init__()
        self.backbone = SmallCNN(n_classes, width, in_ch, n_blocks, in_size)
        self.pool = pool
        self.n_group_evals = 4

    def forward(self, x):
        outs = torch.stack([self.backbone(torch.rot90(x, q, dims=(-2, -1)))
                            for q in range(4)], dim=0)
        return outs.mean(dim=0) if self.pool == "mean" else outs.amax(dim=0)

    def embed(self, x):
        outs = torch.stack([self.backbone.embed(torch.rot90(x, q, dims=(-2, -1)))
                            for q in range(4)], dim=0)
        return outs.mean(dim=0)


class SetOrderSensitiveMLP(nn.Module):
    """Permutation-**SENSITIVE** set encoder (plan §19).

    Flattens the ``(n, d)`` set into one vector and applies an MLP, so the answer
    depends on the ordering of the rows.  That is the point: sorting
    canonicalization is what must supply permutation invariance, and a
    permutation-invariant backbone would make every ordering method score
    identically -- the same failure mode that made the first molecular backbone
    and the globally-pooled CNN useless.
    """

    def __init__(self, n_items: int, d_in: int = 4, hidden: int = 128,
                 n_classes: int = 2, depth: int = 3):
        super().__init__()
        layers, d = [], n_items * d_in
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x):
        return self.head(self.body(x.flatten(1)))


class DeepSets(nn.Module):
    """Exactly permutation-invariant set encoder (plan §19, §2H).

    ``rho(sum_i phi(x_i))``.  Sum pooling makes the invariance exact, so there is
    no ordering decision anywhere and nothing that can tear.  The cost is that
    any genuinely order-dependent structure is unavailable.
    """

    def __init__(self, d_in: int = 4, hidden: int = 128, n_classes: int = 2,
                 depth: int = 3):
        super().__init__()
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        self.phi = nn.Sequential(*layers)
        self.rho = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, n_classes))
        self.n_group_evals = 1

    def forward(self, x):
        return self.rho(self.phi(x).sum(dim=1))


class SetTransformer(nn.Module):
    """Permutation-invariant transformer over set elements (plan §19, §2H).

    Self-attention with **no positional encoding** followed by mean pooling, so
    permutation invariance is exact.  Included because §19 asks for a
    permutation-invariant transformer alongside DeepSets; deliberately small and
    not tuned beyond a credible comparison (§2H).
    """

    def __init__(self, d_in: int = 4, d_model: int = 64, n_heads: int = 4,
                 n_layers: int = 2, n_classes: int = 2):
        super().__init__()
        self.embed = nn.Linear(d_in, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=2 * d_model,
            batch_first=True, dropout=0.0, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(),
                                  nn.Linear(d_model, n_classes))
        self.n_group_evals = 1

    def forward(self, x):
        h = self.enc(self.embed(x))
        return self.head(h.mean(dim=1))
