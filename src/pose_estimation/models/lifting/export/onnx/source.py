from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import torch
from inference_engine import OnnxCheckpointExporter, OnnxCheckpointSource, OnnxModelSource, RuntimeKind

from ...network import DSTformer
from ...settings import LifterSettings
from ..manifest import MotionBertExportManifest


@dataclass(frozen=True, kw_only=True, eq=False)
class MotionBertOnnxSource(OnnxCheckpointSource[MotionBertExportManifest]):
    """
    What is exported of a MotionBERT checkpoint: the network PyTorch runs, from normalized clips to 3D joints.

    Attributes
    ----------
    settings : LifterSettings
        Settings the checkpoint was loaded with.
    network : DSTformer
        The network.
    """

    MODEL_NAME: ClassVar[str] = "lifter"
    EXAMPLE_CLIPS: ClassVar[int] = 2
    EXAMPLE_FRAMES: ClassVar[int] = 3
    FRAME_AXIS: ClassVar[str] = "frames"

    settings: LifterSettings
    network: DSTformer

    @override
    def models(self) -> dict[str, OnnxModelSource]:
        """
        Give the network, with a dynamic number of clips and of frames, as the last clip of a track is never padded.

        Returns
        -------
        dict[str, OnnxModelSource]
            The one model.
        """
        name: str = self.network.INPUT_NAME
        clips: torch.Tensor = torch.zeros(
            self.EXAMPLE_CLIPS, self.EXAMPLE_FRAMES, self.network.JOINT_COUNT, self.network.INPUT_CHANNELS
        )
        return {
            self.MODEL_NAME: OnnxModelSource(
                module=self.network,
                example_inputs={name: clips},
                output_names=(self.network.OUTPUT_NAME,),
                dynamic_axes={name: {0: OnnxCheckpointExporter.BATCH_AXIS, 1: self.FRAME_AXIS}},
            )
        }

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        """
        Save nothing: the settings hold what normalization and clips need.
        """

    @override
    def manifest(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> MotionBertExportManifest:
        """
        Record what the settings that load the export must match.

        Parameters
        ----------
        runtime : RuntimeKind
            Runtime the model was exported for.
        model_names : Mapping[str, str]
            Name to record of the model.

        Returns
        -------
        MotionBertExportManifest
            Manifest of the export.
        """
        return MotionBertExportManifest(
            runtime=runtime,
            source_weights=self.settings.weights.name,
            graph=model_names[self.MODEL_NAME],
            architecture=self.settings.parameters.architecture,
        )
