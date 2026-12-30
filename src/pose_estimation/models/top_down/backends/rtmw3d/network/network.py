from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

import torch

from ..architecture import Rtmw3dArchitecture
from .backbone import CspNextBackbone
from .head import Rtmw3dHead
from .neck import CspNextNeck


class Rtmw3dNetwork(torch.nn.Module):
    """
    The RTMW3D network, which scores the column, row and depth of every keypoint of the person in a crop.

    RTMW3D (Jiang et al., 2024), ported for inference from ``projects/rtmpose3d`` of
    https://github.com/open-mmlab/mmpose at commit 759b39c (Apache-2.0). Parameter names match its checkpoints, which
    load strictly.

    Parameters
    ----------
    architecture : Rtmw3dArchitecture
        Size of the network, that of the checkpoint it loads.
    keypoint_count : int
        Number of keypoints.
    input_width : int
        Width of the crops in pixels.
    input_height : int
        Height of the crops in pixels.
    bin_counts : Sequence[int]
        Number of column, row and depth bins.

    Raises
    ------
    ValueError
        If a side of the crops is not a multiple of ``STRIDE``.
    """

    INPUT_NAME: ClassVar[str] = "crops"
    STRIDE: ClassVar[int] = 32
    """Input pixels per cell of the coarsest feature map."""

    def __init__(
        self,
        architecture: Rtmw3dArchitecture,
        keypoint_count: int,
        input_width: int,
        input_height: int,
        bin_counts: Sequence[int],
    ) -> None:
        super().__init__()
        if input_width % self.STRIDE or input_height % self.STRIDE:
            raise ValueError(f"crop sides must be multiples of {self.STRIDE}. got {input_width}x{input_height}")
        _, _, fine, middle, coarse = CspNextBackbone.channels(architecture)
        cell_count: int = (input_width // self.STRIDE) * (input_height // self.STRIDE)
        self.backbone: CspNextBackbone = CspNextBackbone(architecture)
        self.neck: CspNextNeck = CspNextNeck(fine, middle, coarse)
        self.head: Rtmw3dHead = Rtmw3dHead(coarse, keypoint_count, cell_count, bin_counts)

    def forward(self, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Score the bins of every keypoint.

        Parameters
        ----------
        crops : torch.Tensor
            Normalized RGB crops of shape (N, 3, H, W).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Column, row and depth scores of shape (N, K, bins).
        """
        middle, coarse = self.neck(*self.backbone(crops))
        scores: tuple[torch.Tensor, torch.Tensor, torch.Tensor] = self.head(middle, coarse)
        return scores
