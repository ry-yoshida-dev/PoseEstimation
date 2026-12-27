from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from ......runtime import PoseExportManifest
from ..expert import VitPoseExpert


@dataclass(frozen=True, kw_only=True)
class VitPoseExportManifest(PoseExportManifest):
    """
    What ``VitPoseExporter`` records next to an exported graph, from which ``TopDownSettings`` load it.

    Attributes
    ----------
    runtime : RuntimeKind
        ``ONNX`` when the graph is a file of the directory, ``TRITON`` when it is served by Triton.
    source_weights : str
        ``weights`` of the settings the graph was exported from.
    graph : str
        The graph: its file name in the directory, or its Triton model name.
    expert : VitPoseExpert
        Expert of a ViTPose++ checkpoint the graph runs, which is fixed in it.
    keypoint_count : int
        Number of keypoints the graph predicts.
    input_width : int
        Width of the crops the graph takes, in pixels.
    input_height : int
        Height of the crops the graph takes, in pixels.

    Raises
    ------
    ValueError
        If ``runtime`` is ``PYTORCH`` or the graph name is blank.
    """

    MANIFEST_FILE: ClassVar[str] = "vitpose_export.json"
    EXPORT_KIND: ClassVar[str] = "ViTPose"

    expert: VitPoseExpert
    keypoint_count: int
    input_width: int
    input_height: int
