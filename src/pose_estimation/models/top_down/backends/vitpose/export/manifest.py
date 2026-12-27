from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from .....export_manifest import PoseExportManifest
from ..expert import VitPoseExpert


@dataclass(frozen=True, kw_only=True)
class VitPoseExportManifest(PoseExportManifest):
    """
    What ``VitPoseExporter`` records next to an exported model, from which ``TopDownLoader`` loads it.

    Attributes
    ----------
    expert : VitPoseExpert
        Expert of a ViTPose++ checkpoint the model runs, which is fixed in it.
    keypoint_count : int
        Number of keypoints the model predicts.
    input_width : int
        Width of the crops the model takes, in pixels.
    input_height : int
        Height of the crops the model takes, in pixels.
    """

    MANIFEST_FILE: ClassVar[str] = "vitpose_export.json"
    EXPORT_KIND: ClassVar[str] = "ViTPose"

    expert: VitPoseExpert
    keypoint_count: int
    input_width: int
    input_height: int
