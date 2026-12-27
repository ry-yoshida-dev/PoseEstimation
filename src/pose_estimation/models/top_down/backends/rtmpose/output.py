from __future__ import annotations

from enum import Enum


class RtmPoseOutput(Enum):
    """
    The two outputs of an RTMPose graph, by their names in mmdeploy's ONNX exports, which its decoder reads.

    Attributes
    ----------
    SIMCC_X : str
        Score of every column bin of each keypoint, shape (N, K, W * split_ratio).
    SIMCC_Y : str
        Score of every row bin of each keypoint, shape (N, K, H * split_ratio).
    """

    SIMCC_X = "simcc_x"
    SIMCC_Y = "simcc_y"
