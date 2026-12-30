from __future__ import annotations

from typing import ClassVar

import torch

from .conv_block import ConvBlock
from .cspnext_layer import CspNextLayer


class CspNextNeck(torch.nn.Module):
    """
    Exchanges detail and context between the three feature maps of the backbone, for the head of RTMW3D.

    mmpose's ``CSPNeXtPAFPN`` with ``out_indices=(1, 2)``.

    Parameters
    ----------
    fine : int
        Channels of the feature map at stride 8.
    middle : int
        Channels of the feature map at stride 16.
    coarse : int
        Channels of the feature map at stride 32.
    """

    BLOCK_COUNT: ClassVar[int] = 2

    def __init__(self, fine: int, middle: int, coarse: int) -> None:
        super().__init__()
        self.reduce_layers: torch.nn.ModuleList = torch.nn.ModuleList(
            (ConvBlock(coarse, middle, 1), ConvBlock(middle, fine, 1))
        )
        self.top_down_blocks: torch.nn.ModuleList = torch.nn.ModuleList(
            (self._layer(2 * middle, middle), self._layer(2 * fine, fine))
        )
        self.downsamples: torch.nn.ModuleList = torch.nn.ModuleList(
            (ConvBlock(fine, fine, 3, stride=2), ConvBlock(middle, middle, 3, stride=2))
        )
        self.bottom_up_blocks: torch.nn.ModuleList = torch.nn.ModuleList(
            (self._layer(2 * fine, middle), self._layer(2 * middle, coarse))
        )

    def forward(
        self, fine: torch.Tensor, middle: torch.Tensor, coarse: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Combine the feature maps.

        Parameters
        ----------
        fine : torch.Tensor
            Feature map at stride 8.
        middle : torch.Tensor
            Feature map at stride 16.
        coarse : torch.Tensor
            Feature map at stride 32.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Feature maps at strides 16 and 32.
        """
        reduced_coarse: torch.Tensor = self.reduce_layers[0](coarse)
        merged: torch.Tensor = self.top_down_blocks[0](torch.cat((self._doubled(reduced_coarse), middle), dim=1))
        reduced_middle: torch.Tensor = self.reduce_layers[1](merged)
        finest: torch.Tensor = self.top_down_blocks[1](torch.cat((self._doubled(reduced_middle), fine), dim=1))
        out_middle: torch.Tensor = self.bottom_up_blocks[0](
            torch.cat((self.downsamples[0](finest), reduced_middle), dim=1)
        )
        out_coarse: torch.Tensor = self.bottom_up_blocks[1](
            torch.cat((self.downsamples[1](out_middle), reduced_coarse), dim=1)
        )
        return out_middle, out_coarse

    @classmethod
    def _layer(cls, in_channels: int, out_channels: int) -> CspNextLayer:
        return CspNextLayer(in_channels, out_channels, cls.BLOCK_COUNT, is_backbone=False, is_residual=False)

    @staticmethod
    def _doubled(features: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.interpolate(features, scale_factor=2.0, mode="nearest")
