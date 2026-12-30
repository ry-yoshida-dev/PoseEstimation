from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

import torch

from .conv_block import ConvBlock
from .gated_attention import GatedAttention
from .scale_norm import ScaleNorm


class Rtmw3dHead(torch.nn.Module):
    """
    Turns the feature maps of a crop into the column, row and depth scores of every keypoint (``RTMW3DHead``).

    Parameters
    ----------
    channels : int
        Channels of the feature map at stride 32; the one at stride 16 has half of them.
    keypoint_count : int
        Number of keypoints.
    cell_count : int
        Cells of the feature map at stride 32.
    bin_counts : Sequence[int]
        Number of column, row and depth bins.
    """

    KERNEL_SIZE: ClassVar[int] = 7
    HIDDEN_WIDTH: ClassVar[int] = 256
    UPSCALING: ClassVar[int] = 2

    def __init__(self, channels: int, keypoint_count: int, cell_count: int, bin_counts: Sequence[int]) -> None:
        super().__init__()
        quarter: int = channels // self.UPSCALING**2
        fine_cell_count: int = cell_count * self.UPSCALING**2
        self.ps: torch.nn.PixelShuffle = torch.nn.PixelShuffle(self.UPSCALING)
        self.conv_dec: ConvBlock = self._conv(quarter, quarter)
        self.final_layer: ConvBlock = self._conv(channels, keypoint_count)
        self.final_layer2: ConvBlock = self._conv(channels // 2 + quarter, keypoint_count)
        self.mlp: torch.nn.Sequential = self._projection(cell_count)
        self.mlp2: torch.nn.Sequential = self._projection(fine_cell_count)
        self.gau: GatedAttention = GatedAttention(self.HIDDEN_WIDTH)
        columns, rows, depths = bin_counts
        self.cls_x: torch.nn.Linear = torch.nn.Linear(self.HIDDEN_WIDTH, columns, bias=False)
        self.cls_y: torch.nn.Linear = torch.nn.Linear(self.HIDDEN_WIDTH, rows, bias=False)
        self.cls_z: torch.nn.Linear = torch.nn.Linear(self.HIDDEN_WIDTH, depths, bias=False)

    def forward(self, middle: torch.Tensor, coarse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Score the bins of every keypoint.

        Parameters
        ----------
        middle : torch.Tensor
            Feature map at stride 16.
        coarse : torch.Tensor
            Feature map at stride 32.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Column, row and depth scores of shape (N, K, bins).
        """
        context: torch.Tensor = self.mlp(self.final_layer(coarse).flatten(2))
        detailed: torch.Tensor = torch.cat((self.conv_dec(self.ps(coarse)), middle), dim=1)
        detail: torch.Tensor = self.mlp2(self.final_layer2(detailed).flatten(2))
        features: torch.Tensor = self.gau(torch.cat((context, detail), dim=2))
        return self.cls_x(features), self.cls_y(features), self.cls_z(features)

    @classmethod
    def _conv(cls, in_channels: int, out_channels: int) -> ConvBlock:
        return ConvBlock(in_channels, out_channels, cls.KERNEL_SIZE, activation=torch.nn.ReLU())

    @classmethod
    def _projection(cls, cell_count: int) -> torch.nn.Sequential:
        # Each feature map gives half of the features of a keypoint.
        return torch.nn.Sequential(
            ScaleNorm(cell_count), torch.nn.Linear(cell_count, cls.HIDDEN_WIDTH // 2, bias=False)
        )
