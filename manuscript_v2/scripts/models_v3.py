"""Networks for the v3 GPU validation (Stage C)."""
from __future__ import annotations

import torch
import torch.nn as nn

import mafw


class SmallCNNv3(nn.Module):
    """The 578,978-parameter rotation-SENSITIVE CNN of the baseline study (width 24).

    Identical to ``stabench.models.SmallCNN`` with ``norm="bn"``.  ``norm="gn"``
    replaces every BatchNorm2d(c) by GroupNorm(8, c): same parameter count
    (2c affine parameters), but sample-independent, so a variable number of
    active branches cannot change normalisation statistics (Track B-Controlled).
    """

    def __init__(self, n_classes: int = 2, width: int = 24, in_ch: int = 3,
                 n_blocks: int = 4, in_size: int = 96, norm: str = "bn"):
        super().__init__()
        layers, c = [], in_ch
        for i in range(n_blocks):
            w = width * (2 ** min(i, 2))
            nl = nn.BatchNorm2d(w) if norm == "bn" else nn.GroupNorm(8, w)
            layers += [nn.Conv2d(c, w, 3, padding=1), nl, nn.SiLU(), nn.MaxPool2d(2)]
            c = w
        self.features = nn.Sequential(*layers)
        spatial = in_size // (2 ** n_blocks)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(c * spatial * spatial, 128),
                                  nn.SiLU(), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def c4_power_features(x: torch.Tensor, crop: int = 24) -> torch.Tensor:
    """Exactly C4-invariant log power-spectrum features.

    P(x) = mean_k |FFT2(rot(x,k))|^2 per channel: rotating x only permutes the
    four summands, so P is C4-invariant.  We keep the centred low-frequency
    block |u|,|v| <= crop (3 x 49 x 49 = 7203 features for crop=24).
    (Power spectrum only -- no bispectral phase invariants.)
    """
    P = sum(torch.fft.fft2(mafw.rot(x, k)).abs().square() for k in range(4)) / 4.0
    P = torch.fft.fftshift(P, dim=(-2, -1))
    c = x.shape[-1] // 2
    P = P[..., c - crop:c + crop + 1, c - crop:c + crop + 1]
    return torch.log1p(P).flatten(1)


class InvariantSpectrumNet(nn.Module):
    """C4-invariant 2D spectral classifier: 7203 -> 80 -> 32 -> 2 (578,978 params)."""

    def __init__(self, crop: int = 24, n_classes: int = 2):
        super().__init__()
        d = 3 * (2 * crop + 1) ** 2
        self.crop = crop
        self.mlp = nn.Sequential(nn.Linear(d, 80), nn.SiLU(), nn.Linear(80, 32), nn.SiLU(),
                                 nn.Linear(32, n_classes))

    def forward(self, x):
        return self.mlp(c4_power_features(x, self.crop))


def count_params(m):
    return sum(p.numel() for p in m.parameters())
