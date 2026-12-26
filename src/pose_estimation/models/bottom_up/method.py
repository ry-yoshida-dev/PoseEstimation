from __future__ import annotations

from enum import Enum

from .methods import RtmoParameters
from .parameter import BottomUpParameters


class BottomUpMethod(Enum):
    """
    Model family of a one-stage estimator, which finds persons and their keypoints in whole images at once.

    Attributes
    ----------
    RTMO : str
        RTMO (Lu et al., CVPR 2024): YOLO-style one-stage pose estimation with dynamic coordinate classification, from
        OpenMMLab's ONNX exports, whose graphs end with non-maximum suppression; ``RtmoParameters``.
    """

    RTMO = "rtmo"

    @property
    def parameters_type(self) -> type[BottomUpParameters]:
        """
        Parameter dataclass of the method, which the ``parameters`` section of its settings builds.

        Returns
        -------
        type[BottomUpParameters]
            ``RtmoParameters``.
        """
        match self:
            case BottomUpMethod.RTMO:
                return RtmoParameters
