from __future__ import annotations

from typing import ClassVar

import torch


class ScaleNorm(torch.nn.Module):
    """
    Scales every feature vector to one learned length, before the linear layers of the RTMW3D head.

    Parameters
    ----------
    width : int
        Length of the vectors.
    """

    MINIMUM_NORM: ClassVar[float] = 1e-5

    def __init__(self, width: int) -> None:
        super().__init__()
        self.scale: float = width**-0.5
        self.g: torch.nn.Parameter = torch.nn.Parameter(torch.ones(1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Normalize the vectors.

        Parameters
        ----------
        features : torch.Tensor
            Features of shape (N, K, width).

        Returns
        -------
        torch.Tensor
            Features of the same shape.
        """
        norms: torch.Tensor = features.square().sum(dim=-1, keepdim=True).sqrt() * self.scale
        return features / norms.clamp(min=self.MINIMUM_NORM) * self.g
