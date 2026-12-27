from __future__ import annotations

from enum import Enum

from .parameters import TopDownParameters
from .rtmpose import RtmPoseParameters
from .vitpose import VitPoseParameters


class TopDownBackend(Enum):
    """
    Model family of a top-down estimator, which decides how its weights are loaded and its outputs decoded.

    Attributes
    ----------
    VITPOSE : str
        ViTPose and ViTPose++ (Xu et al., NeurIPS 2022, TPAMI 2023): a plain vision transformer with unbiased
        heatmaps, loaded with transformers and run with PyTorch or exported to ONNX; ``VitPoseParameters``.
    RTMPOSE : str
        RTMPose (Jiang et al., 2023): CSPNeXt with SimCC coordinate classification, from OpenMMLab's ONNX exports;
        ``RtmPoseParameters``. RTMW (Jiang et al., 2024) and DWPose (Yang et al., ICCVW 2023) are RTMPose checkpoints
        for 133 whole-body keypoints, which the same code runs with the same parameters.
    """

    VITPOSE = "vitpose"
    RTMPOSE = "rtmpose"

    @property
    def parameters_type(self) -> type[TopDownParameters]:
        """
        Parameter dataclass of the backend, which the ``parameters`` section of its settings builds.

        Returns
        -------
        type[TopDownParameters]
            ``VitPoseParameters`` for ViTPose, ``RtmPoseParameters`` for RTMPose.
        """
        match self:
            case TopDownBackend.VITPOSE:
                return VitPoseParameters
            case TopDownBackend.RTMPOSE:
                return RtmPoseParameters
