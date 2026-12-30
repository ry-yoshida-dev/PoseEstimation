from __future__ import annotations

from typing import ClassVar

import torch

from ..architecture import Rtmw3dArchitecture
from .conv_block import ConvBlock
from .cspnext_layer import CspNextLayer
from .pyramid_pooling import PyramidPooling


class CspNextBackbone(torch.nn.Module):
    """
    CSPNeXt (RTMDet, Lyu et al., 2022), which turns a crop into feature maps at strides 8, 16 and 32 for RTMW3D.

    Parameters
    ----------
    architecture : Rtmw3dArchitecture
        Factors of the depth and the width.
    """

    STAGE_CHANNELS: ClassVar[tuple[int, ...]] = (64, 128, 256, 512, 1024)
    """Channels of the stem and the four stages at ``widen_factor`` 1."""
    STAGE_BLOCKS: ClassVar[tuple[int, ...]] = (3, 6, 6, 3)
    """Blocks of the four stages at ``deepen_factor`` 1."""

    def __init__(self, architecture: Rtmw3dArchitecture) -> None:
        super().__init__()
        stem, *stages = self.channels(architecture)
        half: int = stem // 2
        self.stem: torch.nn.Sequential = torch.nn.Sequential(
            ConvBlock(3, half, 3, stride=2), ConvBlock(half, half, 3), ConvBlock(half, stem, 3)
        )
        first, second, third, last = (max(round(count * architecture.deepen_factor), 1) for count in self.STAGE_BLOCKS)
        self.stage1: torch.nn.Sequential = self._stage(stem, stages[0], first)
        self.stage2: torch.nn.Sequential = self._stage(stages[0], stages[1], second)
        self.stage3: torch.nn.Sequential = self._stage(stages[1], stages[2], third)
        self.stage4: torch.nn.Sequential = torch.nn.Sequential(
            ConvBlock(stages[2], stages[3], 3, stride=2),
            PyramidPooling(stages[3]),
            CspNextLayer(stages[3], stages[3], last, is_backbone=True, is_residual=False),
        )

    @classmethod
    def channels(cls, architecture: Rtmw3dArchitecture) -> tuple[int, ...]:
        """
        Channels of the stem and of every stage, of which the neck takes the last three.

        Parameters
        ----------
        architecture : Rtmw3dArchitecture
            Factors of the depth and the width.

        Returns
        -------
        tuple[int, ...]
            Five numbers of channels.
        """
        return tuple(int(channels * architecture.widen_factor) for channels in cls.STAGE_CHANNELS)

    def forward(self, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute the feature maps of crops.

        Parameters
        ----------
        crops : torch.Tensor
            Normalized crops of shape (N, 3, H, W).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Feature maps at strides 8, 16 and 32.
        """
        fine: torch.Tensor = self.stage2(self.stage1(self.stem(crops)))
        middle: torch.Tensor = self.stage3(fine)
        coarse: torch.Tensor = self.stage4(middle)
        return fine, middle, coarse

    @staticmethod
    def _stage(in_channels: int, out_channels: int, block_count: int) -> torch.nn.Sequential:
        return torch.nn.Sequential(
            ConvBlock(in_channels, out_channels, 3, stride=2),
            CspNextLayer(out_channels, out_channels, block_count, is_backbone=True, is_residual=True),
        )
