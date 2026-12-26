from __future__ import annotations

from enum import Enum

import torch
import torch.nn.functional as functional


class BlurBorder(Enum):
    """
    Values a Gaussian blur assumes beyond the edges of a map.

    Attributes
    ----------
    REFLECT_101 : str
        Mirrored without repeating the edge (``dcb|abcd|cba``), OpenCV's default ``BORDER_REFLECT_101``.
    SYMMETRIC : str
        Mirrored with the edge repeated (``cba|abcd|dcb``), SciPy's ``mode='reflect'``.
    ZERO : str
        Zeros, as mmpose's ``gaussian_blur`` pads heatmaps before blurring them.
    """

    REFLECT_101 = "reflect_101"
    SYMMETRIC = "symmetric"
    ZERO = "zero"

    def pad(self, maps: torch.Tensor, radius: int) -> torch.Tensor:
        """
        Extend maps by ``radius`` on every side.

        Parameters
        ----------
        maps : torch.Tensor
            Maps of shape (B, H, W).
        radius : int
            Width of the extension.

        Returns
        -------
        torch.Tensor
            Maps of shape (B, H + 2 radius, W + 2 radius).
        """
        if radius == 0:
            return maps
        match self:
            case BlurBorder.REFLECT_101:
                return functional.pad(maps.unsqueeze(1), (radius, radius, radius, radius), mode="reflect").squeeze(1)
            case BlurBorder.ZERO:
                return functional.pad(maps, (radius, radius, radius, radius), mode="constant", value=0.0)
            case BlurBorder.SYMMETRIC:
                rows: torch.Tensor = torch.cat((maps[:, :radius].flip(1), maps, maps[:, -radius:].flip(1)), dim=1)
                return torch.cat((rows[:, :, :radius].flip(2), rows, rows[:, :, -radius:].flip(2)), dim=2)
