from __future__ import annotations

import torch


class ConvBlock(torch.nn.Module):
    """
    Convolution, batch normalization and activation, the unit every part of the RTMW3D network is built of.

    mmcv's ``ConvModule`` as the configs use it, padded to keep the size at stride 1.

    Parameters
    ----------
    in_channels : int
        Channels of the input.
    out_channels : int
        Channels of the output.
    kernel_size : int
        Odd size of the kernel.
    stride : int
        Step of the kernel.
    groups : int
        Groups of the convolution; ``in_channels`` makes it depthwise.
    activation : torch.nn.Module | None
        Activation; None takes SiLU, that of the backbone and the neck.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        groups: int = 1,
        activation: torch.nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.conv: torch.nn.Conv2d = torch.nn.Conv2d(
            in_channels, out_channels, kernel_size, stride, padding=kernel_size // 2, groups=groups, bias=False
        )
        self.bn: torch.nn.BatchNorm2d = torch.nn.BatchNorm2d(out_channels)
        self.activate: torch.nn.Module = torch.nn.SiLU() if activation is None else activation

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
            Feature map with ``out_channels`` channels.
        """
        out: torch.Tensor = self.activate(self.bn(self.conv(features)))
        return out
