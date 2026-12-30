from __future__ import annotations

import torch

from .channel_attention import ChannelAttention
from .conv_block import ConvBlock
from .cspnext_block import CspNextBlock


class CspNextLayer(torch.nn.Module):
    """
    Cross stage partial layer of CSPNeXt: half of the channels run through blocks, the other half around them.

    Parameters
    ----------
    in_channels : int
        Channels of the input.
    out_channels : int
        Channels of the output.
    block_count : int
        Number of blocks.
    is_backbone : bool
        Whether the layer is one of the backbone, whose joined halves pass a channel attention; those of the neck do
        not.
    is_residual : bool
        Whether the blocks add their input to their output.
    """

    def __init__(
        self, in_channels: int, out_channels: int, block_count: int, *, is_backbone: bool, is_residual: bool
    ) -> None:
        super().__init__()
        half: int = out_channels // 2
        self.main_conv: ConvBlock = ConvBlock(in_channels, half, 1)
        self.short_conv: ConvBlock = ConvBlock(in_channels, half, 1)
        self.final_conv: ConvBlock = ConvBlock(2 * half, out_channels, 1)
        self.blocks: torch.nn.Sequential = torch.nn.Sequential(
            *(CspNextBlock(half, is_residual) for _ in range(block_count))
        )
        self.attention: torch.nn.Module = ChannelAttention(2 * half) if is_backbone else torch.nn.Identity()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Apply the layer.

        Parameters
        ----------
        features : torch.Tensor
            Feature map of shape (N, C, H, W).

        Returns
        -------
        torch.Tensor
            Feature map with ``out_channels`` channels.
        """
        halves: tuple[torch.Tensor, torch.Tensor] = (self.blocks(self.main_conv(features)), self.short_conv(features))
        out: torch.Tensor = self.final_conv(self.attention(torch.cat(halves, dim=1)))
        return out
