from __future__ import annotations

from collections import OrderedDict

import torch

from .conv_block import ConvBlock


class CspNextBlock(torch.nn.Module):
    """
    Residual block of the CSPNeXt stages: a convolution and a depthwise separable one with a 5 x 5 kernel.

    Parameters
    ----------
    channels : int
        Channels of the input and the output.
    is_residual : bool
        Whether the input is added to the output.
    """

    def __init__(self, channels: int, is_residual: bool) -> None:
        super().__init__()
        self.conv1: ConvBlock = ConvBlock(channels, channels, 3)
        self.conv2: torch.nn.Sequential = torch.nn.Sequential(
            OrderedDict(
                [
                    ("depthwise_conv", ConvBlock(channels, channels, 5, groups=channels)),
                    ("pointwise_conv", ConvBlock(channels, channels, 1)),
                ]
            )
        )
        self.is_residual: bool = is_residual

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Apply the block.

        Parameters
        ----------
        features : torch.Tensor
            Feature map of shape (N, C, H, W).

        Returns
        -------
        torch.Tensor
            Feature map of the same shape.
        """
        out: torch.Tensor = self.conv2(self.conv1(features))
        return out + features if self.is_residual else out
