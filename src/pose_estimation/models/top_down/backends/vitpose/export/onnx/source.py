from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import torch
from inference_engine import OnnxCheckpointSource, OnnxModelSource, RuntimeKind

from .....settings import TopDownSettings
from ...keypoint_decoder import VitPoseKeypointDecoder
from ...network import VitPoseNetwork
from ...parameters import VitPoseParameters
from ..manifest import VitPoseExportManifest


@dataclass(frozen=True, kw_only=True, eq=False)
class VitPoseOnnxSource(OnnxCheckpointSource[VitPoseExportManifest]):
    """
    What is exported of a ViTPose checkpoint: the network PyTorch runs, from normalized crops to heatmaps.

    Attributes
    ----------
    settings : TopDownSettings
        Settings the checkpoint was loaded with.
    parameters : VitPoseParameters
        Their ``backend_parameters``.
    network : VitPoseNetwork
        The network of one expert.
    """

    MODEL_NAME: ClassVar[str] = "estimator"
    EXAMPLE_COUNT: ClassVar[int] = 2

    settings: TopDownSettings
    parameters: VitPoseParameters
    network: VitPoseNetwork

    @override
    def models(self) -> dict[str, OnnxModelSource]:
        """
        Give the network, with a dynamic number of crops.

        Returns
        -------
        dict[str, OnnxModelSource]
            The one model.
        """
        crops: torch.Tensor = torch.zeros(self.EXAMPLE_COUNT, 3, self.settings.input_height, self.settings.input_width)
        return {
            self.MODEL_NAME: OnnxModelSource(
                module=self.network,
                example_inputs={self.network.INPUT_NAME: crops},
                output_names=(VitPoseKeypointDecoder.OUTPUT_NAME,),
            )
        }

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        """
        Save nothing: the settings hold what cropping and decoding need.
        """

    @override
    def manifest(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> VitPoseExportManifest:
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
        VitPoseExportManifest
            Manifest of the export.
        """
        return VitPoseExportManifest(
            runtime=runtime,
            source_weights=self.settings.weights.name,
            graph=model_names[self.MODEL_NAME],
            expert=self.parameters.expert,
            keypoint_count=self.network.keypoint_count,
            input_width=self.settings.input_width,
            input_height=self.settings.input_height,
        )
