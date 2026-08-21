"""Abstract group interface.

Every group used in the benchmark must support the operations required by the
metrics and orbit solver: identity, sampling, composition, inversion, a linear
action on objects, an intrinsic (bi-invariant) distance, an optional dense grid,
and element validation.  See EXPERIMENTS_PLAN.md ("Every group implementation
must support ...") and the paper (Definition 2.1, Assumption 2.2).

Conventions
-----------
* Group elements are batched tensors with a leading batch dimension ``B``.
* Objects acted on are point clouds of shape ``(B, N, D)`` where ``D`` matches
  the group's ``point_dim`` (permutations accept any ``D``).
* ``act(g, x)`` returns ``g . x`` for the *left* action.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class Group(ABC):
    """Base class for a compact group acting by isometries on point clouds."""

    #: Human readable identifier, e.g. ``"SO3"``.
    name: str = "Group"
    #: Ambient dimension the group acts on (permutations override the check).
    point_dim: int = 3
    #: Whether ``grid`` returns an *exhaustive* enumeration of the group.
    has_dense_grid: bool = False

    # -- core group operations ------------------------------------------------
    @abstractmethod
    def identity(self, batch: int = 1, device=None, dtype=torch.float32) -> torch.Tensor:
        """Return ``batch`` copies of the identity element."""

    @abstractmethod
    def sample(self, batch: int, device=None, dtype=torch.float32,
               generator: torch.Generator | None = None) -> torch.Tensor:
        """Draw ``batch`` (approximately Haar-)uniform elements."""

    @abstractmethod
    def compose(self, g: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Return the product ``g h``."""

    @abstractmethod
    def inverse(self, g: torch.Tensor) -> torch.Tensor:
        """Return ``g^{-1}``."""

    @abstractmethod
    def act(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Apply the left action ``g . x`` to a point cloud ``(B, N, D)``."""

    @abstractmethod
    def distance(self, g: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Intrinsic distance ``d(g, h)`` on the group, shape ``(B,)``."""

    def grid(self, n: int, device=None, dtype=torch.float32) -> torch.Tensor:
        """Return a set of group elements covering ``G`` (coarse if not dense)."""
        raise NotImplementedError(f"{self.name} does not implement a grid")

    @abstractmethod
    def validate(self, g: torch.Tensor, tol: float = 1e-4) -> torch.Tensor:
        """Boolean mask ``(B,)`` flagging elements that are valid group members."""

    # -- convenience ----------------------------------------------------------
    def random_transform(self, x: torch.Tensor,
                         generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(g . x, g)`` for a freshly sampled ``g``."""
        g = self.sample(x.shape[0], device=x.device, dtype=x.dtype, generator=generator)
        return self.act(g, x), g

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<Group {self.name} point_dim={self.point_dim}>"
