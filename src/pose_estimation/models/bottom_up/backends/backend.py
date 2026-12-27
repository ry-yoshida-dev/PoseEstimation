from __future__ import annotations

from enum import Enum

from .rtmo import RtmoParameters


class BottomUpBackend(Enum):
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
    def parameters_type(self) -> type[RtmoParameters]:
        """
        Parameter dataclass of the backend, which the ``parameters`` section of its settings builds.

        Returns
        -------
        type[RtmoParameters]
            ``RtmoParameters``.
        """
        match self:
            case BottomUpBackend.RTMO:
                return RtmoParameters
