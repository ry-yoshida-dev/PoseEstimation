from __future__ import annotations

from enum import Enum

from ...cropping import CropAlignment
from .methods import RtmPoseParameters, VitPoseParameters
from .parameter import TopDownParameters


class TopDownMethod(Enum):
    """
    Model family of a top-down estimator, which decides how its weights are loaded and its outputs decoded.

    Attributes
    ----------
    VITPOSE : str
        ViTPose and ViTPose++ (Xu et al., NeurIPS 2022, TPAMI 2023): a plain vision transformer with unbiased
        heatmaps, loaded with transformers and run with PyTorch; ``VitPoseParameters``.
    RTMPOSE : str
        RTMPose (Jiang et al., 2023): CSPNeXt with SimCC coordinate classification, from OpenMMLab's ONNX exports;
        ``RtmPoseParameters``.
    RTMW : str
        RTMW (Jiang et al., 2024): RTMPose for 133 whole-body keypoints trained on Cocktail14, from ONNX exports; the
        graphs and decoding of RTMPose, so ``RtmPoseParameters``.
    DWPOSE : str
        DWPose (Yang et al., ICCVW 2023): RTMPose distilled for 133 whole-body keypoints, from ONNX exports; the graphs
        and decoding of RTMPose, so ``RtmPoseParameters``.
    """

    VITPOSE = "vitpose"
    RTMPOSE = "rtmpose"
    RTMW = "rtmw"
    DWPOSE = "dwpose"

    @property
    def parameters_type(self) -> type[TopDownParameters]:
        """
        Parameter dataclass of the method, which the ``parameters`` section of its settings builds.

        Returns
        -------
        type[TopDownParameters]
            ``VitPoseParameters`` for ViTPose, ``RtmPoseParameters`` for the RTMPose family.
        """
        match self:
            case TopDownMethod.VITPOSE:
                return VitPoseParameters
            case TopDownMethod.RTMPOSE | TopDownMethod.RTMW | TopDownMethod.DWPOSE:
                return RtmPoseParameters

    @property
    def trained_alignment(self) -> CropAlignment:
        """
        Crop alignment the models of the family were trained with, which their decoder inverts.

        Returns
        -------
        CropAlignment
            ``UNBIASED`` for ViTPose (UDP), ``STANDARD`` for the RTMPose family.
        """
        match self:
            case TopDownMethod.VITPOSE:
                return CropAlignment.UNBIASED
            case TopDownMethod.RTMPOSE | TopDownMethod.RTMW | TopDownMethod.DWPOSE:
                return CropAlignment.STANDARD
