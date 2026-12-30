from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from ......export import ExportedPoseModels


@dataclass(frozen=True, kw_only=True)
class ExportedRtmw3dModels(ExportedPoseModels):
    """
    What ``Rtmw3dExporter`` records next to an exported model, from which ``TopDownLoader`` loads it.

    Attributes
    ----------
    input_width : int
        Width of the crops the model takes, in pixels.
    input_height : int
        Height of the crops the model takes, in pixels.
    """

    FILE_NAME: ClassVar[str] = "rtmw3d_export.json"
    EXPORT_KIND: ClassVar[str] = "RTMW3D"

    input_width: int
    input_height: int
