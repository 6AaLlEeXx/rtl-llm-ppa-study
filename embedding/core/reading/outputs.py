"""The vectors an embedding configuration returns per item, by name: ``"main"``, the read of the input,
L2-normalised if ``embedding.normalize``. (One name today; the pipelines write one result folder per name.)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class Outputs:
    """Only the main vector."""
    needs: dict[str, str] = {}

    def __init__(self, normalize: bool):
        self.normalize = normalize

    def names(self) -> list[str]:
        """Names of the vectors ``assemble`` returns."""
        return ["main"]

    def norm(self, v: torch.Tensor) -> torch.Tensor:
        """L2-normalise if ``embedding.normalize``."""
        return F.normalize(v, dim=-1) if self.normalize else v

    def assemble(self, final: torch.Tensor) -> dict[str, torch.Tensor]:
        """Output name -> [B, D'] vectors from the read."""
        return {"main": self.norm(final)}
