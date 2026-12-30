from __future__ import annotations

from collections.abc import Mapping
from enum import Enum

from dataclass_initializer import DataclassInitializer

from .rtmpose import RtmPoseParameters
from .rtmw3d import Rtmw3dParameters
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
    RTMW3D : str
        RTMW3D (Jiang et al., 2024): RTMPose for 133 whole-body keypoints that also estimates the depth of each from the
        hips, from OpenMMLab's checkpoints, run with PyTorch or exported to ONNX; ``Rtmw3dParameters``.
    """

    VITPOSE = "vitpose"
    RTMPOSE = "rtmpose"
    RTMW3D = "rtmw3d"

    @property
    def is_depth_estimated(self) -> bool:
        """
        Whether the poses have relative depths, which 3D poses are reconstructed from.

        Returns
        -------
        bool
            True for RTMW3D only.
        """
        return self is TopDownBackend.RTMW3D

    def build_parameters(
        self, values: Mapping[str, object | None]
    ) -> VitPoseParameters | RtmPoseParameters | Rtmw3dParameters:
        """
        Build the parameters of the backend from the ``parameters`` section of its settings.

        Parameters
        ----------
        values : Mapping[str, object | None]
            Fields of the backend's parameter dataclass; missing ones take their defaults.

        Returns
        -------
        VitPoseParameters | RtmPoseParameters | Rtmw3dParameters
            The parameters.

        Raises
        ------
        ValueError
            If a field is unknown or a value invalid.
        TypeError
            If a value has another type.
        """
        match self:
            case TopDownBackend.VITPOSE:
                return DataclassInitializer.build(VitPoseParameters, values)
            case TopDownBackend.RTMPOSE:
                return DataclassInitializer.build(RtmPoseParameters, values)
            case TopDownBackend.RTMW3D:
                return DataclassInitializer.build(Rtmw3dParameters, values)
