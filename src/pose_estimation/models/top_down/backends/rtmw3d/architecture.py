import math
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class Rtmw3dArchitecture:
    """
    Size of the RTMW3D network a checkpoint holds, the ``architecture`` section of its parameters.

    The fields of the ``backbone`` section of mmpose's ``projects/rtmpose3d/configs``; the sizes of the neck and the
    head follow from them.

    Attributes
    ----------
    deepen_factor : float
        Factor of the number of blocks per stage: 1.0 for RTMW3D-L, 1.33 for RTMW3D-X.
    widen_factor : float
        Factor of the number of channels: 1.0 for RTMW3D-L, 1.25 for RTMW3D-X.

    Raises
    ------
    ValueError
        If a factor is not positive and finite.
    """

    deepen_factor: float = 1.0
    widen_factor: float = 1.0

    def __post_init__(self) -> None:
        if any(not math.isfinite(factor) or factor <= 0.0 for factor in (self.deepen_factor, self.widen_factor)):
            raise ValueError(f"architecture factors must be positive and finite. got {self}")
