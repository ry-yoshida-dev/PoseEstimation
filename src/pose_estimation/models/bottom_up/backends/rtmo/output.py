from __future__ import annotations

from enum import Enum


class RtmoOutput(Enum):
    """
    The two outputs of an RTMO graph, by their names in mmdeploy's ONNX exports, which ``RtmoPoseEstimator`` reads.

    Attributes
    ----------
    DETS : str
        Boxes and scores (x1, y1, x2, y2, score) of the persons in input pixels, shape (B, N, 5).
    KEYPOINTS : str
        Their keypoints (x, y, score) in input pixels, shape (B, N, K, 3).
    """

    DETS = "dets"
    KEYPOINTS = "keypoints"
