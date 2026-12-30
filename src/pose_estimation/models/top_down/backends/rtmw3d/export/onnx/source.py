from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import torch
from inference_engine import OnnxCheckpointSource, OnnxModelSource, RuntimeKind

from .....settings import TopDownSettings
from ...keypoint_decoder import Rtmw3dKeypointDecoder
from ...network import Rtmw3dNetwork
from ..models import ExportedRtmw3dModels


@dataclass(frozen=True, kw_only=True, eq=False)
class Rtmw3dOnnxSource(OnnxCheckpointSource[ExportedRtmw3dModels]):
    """
    What is exported of an RTMW3D checkpoint: the network PyTorch runs, from normalized crops to scores.

    Attributes
    ----------
    settings : TopDownSettings
        Settings the checkpoint was loaded with.
    decoder : Rtmw3dKeypointDecoder
        Decoder reading the outputs of the model.
    network : Rtmw3dNetwork
        The network.
    """

    MODEL_NAME: ClassVar[str] = "estimator"
    EXAMPLE_COUNT: ClassVar[int] = 2

    settings: TopDownSettings
    decoder: Rtmw3dKeypointDecoder
    network: Rtmw3dNetwork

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
                output_names=self.decoder.output_names,
            )
        }

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        """
        Save nothing: the settings hold what cropping and decoding need.
        """

    @override
    def exported_models(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> ExportedRtmw3dModels:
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
        ExportedRtmw3dModels
            Exported models.
        """
        return ExportedRtmw3dModels(
            runtime=runtime,
            source_weights=self.settings.weights.name,
            graph=model_names[self.MODEL_NAME],
            input_width=self.settings.input_width,
            input_height=self.settings.input_height,
        )
