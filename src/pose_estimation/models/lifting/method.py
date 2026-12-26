from __future__ import annotations

from enum import Enum

from .methods import MotionBertParameters
from .parameter import LifterParameters


class LifterMethod(Enum):
    """
    Model family of a 3D pose lifter.

    Attributes
    ----------
    MOTIONBERT : str
        MotionBERT (Zhu et al., ICCV 2023): a dual-stream spatio-temporal transformer lifting Human3.6M-17 2D motion
        of up to 243 frames to 3D; ``MotionBertParameters``.
    """

    MOTIONBERT = "motionbert"

    @property
    def parameters_type(self) -> type[LifterParameters]:
        """
        Parameter dataclass of the method, which the ``parameters`` section of its settings builds.

        Returns
        -------
        type[LifterParameters]
            ``MotionBertParameters``.
        """
        match self:
            case LifterMethod.MOTIONBERT:
                return MotionBertParameters
