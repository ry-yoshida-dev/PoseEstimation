from __future__ import annotations

from typing import ClassVar

import torch

from .conv_block import ConvBlock


class PyramidPooling(torch.nn.Module):
    """
    Joins maxima over windows of several sizes, so the last backbone stage of RTMW3D sees more of the crop.

    mmpose's ``SPPBottleneck``.

    Parameters
    ----------
    channels : int
        Channels of the input and the output.
    """

    WINDOW_SIZES: ClassVar[tuple[int, ...]] = (5, 9, 13)

    def __init__(self, channels: int) -> None:
        super().__init__()
        half: int = channels // 2
        self.conv1: ConvBlock = ConvBlock(channels, half, 1)
        self.poolings: torch.nn.ModuleList = torch.nn.ModuleList(
            torch.nn.MaxPool2d(size, stride=1, padding=size // 2) for size in self.WINDOW_SIZES
        )
        self.conv2: ConvBlock = ConvBlock(half * (len(self.WINDOW_SIZES) + 1), channels, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Pool the feature map.

        Parameters
        ----------
        features : torch.Tensor
            Feature map of shape (N, C, H, W).

        Returns
        -------
        torch.Tensor
            Feature map of the same shape.
        """
        reduced: torch.Tensor = self.conv1(features)
        out: torch.Tensor = self.conv2(torch.cat([reduced, *(pooling(reduced) for pooling in self.poolings)], dim=1))
        return out
