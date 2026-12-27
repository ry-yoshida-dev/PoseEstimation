from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import override

from inference_engine import ExportManifest, ModelRuntime, RuntimeSettings
from license_kit import LicenseExpression
from model_downloader import ModelDownloader, WeightsSettings

from ..weights import POSE_WEIGHTS


@dataclass(frozen=True, kw_only=True)
class PoseExportManifest(ExportManifest):
    """
    What an export directory of a pose model records, and how its model is opened again.

    The base of the manifests of ViTPose and MotionBERT, which name their file and add what the settings must match.

    Attributes
    ----------
    runtime : RuntimeKind
        ``ONNX`` when the model is a file of the directory, ``TRITON`` when it is served by Triton.
    source_weights : str
        ``weights.name`` of the settings the model was exported from, whose license a loaded export has.
    graph : str
        The model: its file name in the directory, or its Triton model name. Named as in the files of version 0.3.0,
        which still load.

    Raises
    ------
    ValueError
        If ``runtime`` is ``PYTORCH`` or the model name is blank.
    """

    source_weights: str
    graph: str

    @override
    def recorded_models(self) -> dict[str, str]:
        """
        Name of the model of the export.

        Returns
        -------
        dict[str, str]
            The one name, under the key it is recorded with.
        """
        return {"graph": self.graph}

    def open_model(
        self,
        directory: Path,
        execution: RuntimeSettings,
        weights: WeightsSettings,
        model_downloader: ModelDownloader,
    ) -> tuple[ModelRuntime, LicenseExpression]:
        """
        Open the exported model, checking the intended use of the weights it was made from first.

        Parameters
        ----------
        directory : Path
            Export directory this manifest was read from.
        execution : RuntimeSettings
            Runtime and device.
        weights : WeightsSettings
            Weights of the settings, whose ``license`` is that of local weights the export was made from.
        model_downloader : ModelDownloader
            Its use policy is checked; nothing is downloaded.

        Returns
        -------
        tuple[ModelRuntime, LicenseExpression]
            The model, and the license of the weights it was made from.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If the export was made for another runtime, or a license is given for catalog weights, which declare their
            own.
        """
        self.check_runtime(execution.runtime, directory)
        license: LicenseExpression = model_downloader.check_use(
            POSE_WEIGHTS, replace(weights, name=self.source_weights)
        )
        return execution.open_model(directory, self.graph), license
