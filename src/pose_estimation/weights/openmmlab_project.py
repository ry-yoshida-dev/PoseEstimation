from __future__ import annotations

from enum import Enum


class OpenMmlabProject(Enum):
    """
    Folder of OpenMMLab's download server an ONNX archive lies in, below ``mmpose/v1/projects/``.

    Attributes
    ----------
    RTMPOSE_V1 : str
        RTMPose and DWPose.
    RTMW : str
        RTMW.
    RTMO : str
        RTMO.
    """

    RTMPOSE_V1 = "rtmposev1"
    RTMW = "rtmw"
    RTMO = "rtmo"
