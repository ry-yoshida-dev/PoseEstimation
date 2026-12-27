from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from ...export_manifest import PoseExportManifest
from ..architecture import MotionBertArchitecture


@dataclass(frozen=True, kw_only=True)
class MotionBertExportManifest(PoseExportManifest):
    """
    What ``MotionBertExporter`` records next to an exported model, from which ``LifterLoader`` loads it.

    Attributes
    ----------
    architecture : MotionBertArchitecture
        Size of the exported network, whose ``max_length`` limits the frames of a clip.
    """

    MANIFEST_FILE: ClassVar[str] = "motionbert_export.json"
    EXPORT_KIND: ClassVar[str] = "MotionBERT"

    architecture: MotionBertArchitecture
