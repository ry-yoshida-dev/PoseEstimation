from __future__ import annotations

from enum import Enum

import torch


class RtmPoseScoreRule(Enum):
    """
    How the confidence of an RTMPose keypoint follows from its best column score and its best row score.

    Attributes
    ----------
    MINIMUM : str
        The smaller peak, as mmpose's ``get_simcc_maximum`` computes it (``mmpose/codecs/utils/post_processing.py``,
        commit 759b39c), the decoder of the official RTMPose, RTMW and DWPose evaluation and of mmdeploy.
    MEAN : str
        The mean of both peaks, as rtmlib's ``get_simcc_maximum`` computes it
        (``rtmlib/tools/pose_estimation/post_processings.py``, commit 5ea82df).
    """

    MINIMUM = "minimum"
    MEAN = "mean"

    def combine(self, peak_x: torch.Tensor, peak_y: torch.Tensor) -> torch.Tensor:
        """
        Combine the per-axis peaks.

        Parameters
        ----------
        peak_x : torch.Tensor
            Maximum of each x vector.
        peak_y : torch.Tensor
            Maximum of each y vector, of the same shape.

        Returns
        -------
        torch.Tensor
            Scores of the same shape.
        """
        match self:
            case RtmPoseScoreRule.MINIMUM:
                return torch.minimum(peak_x, peak_y)
            case RtmPoseScoreRule.MEAN:
                return (peak_x + peak_y) * 0.5
