from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from ......runtime import PoseExportManifest
from ..architecture import MotionBertArchitecture


@dataclass(frozen=True, kw_only=True)
class MotionBertExportManifest(PoseExportManifest):
    """
    What ``MotionBertExporter`` records next to an exported graph, from which ``LifterSettings`` load it.

    Attributes
    ----------
    runtime : RuntimeKind
        ``ONNX`` when the graph is a file of the directory, ``TRITON`` when it is served by Triton.
    source_weights : str
        ``weights`` of the settings the graph was exported from.
    graph : str
        The graph: its file name in the directory, or its Triton model name.
    architecture : MotionBertArchitecture
        Size of the exported network, whose ``max_length`` limits the frames of a clip.

    Raises
    ------
    ValueError
        If ``runtime`` is ``PYTORCH`` or the graph name is blank.
    """

    MANIFEST_FILE: ClassVar[str] = "motionbert_export.json"
    EXPORT_KIND: ClassVar[str] = "MotionBERT"

    architecture: MotionBertArchitecture
