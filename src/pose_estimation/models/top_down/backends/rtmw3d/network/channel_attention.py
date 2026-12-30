from __future__ import annotations

import torch


class ChannelAttention(torch.nn.Module):
    """
    Weights the channels of a feature map by their mean over the image, in the backbone stages of RTMW3D.

    Parameters
    ----------
    channels : int
        Channels of the feature map.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.fc: torch.nn.Conv2d = torch.nn.Conv2d(channels, channels, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Weight the channels.

        Parameters
        ----------
        features : torch.Tensor
            Feature map of shape (N, C, H, W).

        Returns
        -------
        torch.Tensor
            Feature map of the same shape.
        """
        weights: torch.Tensor = self.fc(features.mean(dim=(2, 3), keepdim=True))
        return features * torch.nn.functional.hardsigmoid(weights)
