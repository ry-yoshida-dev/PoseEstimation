from __future__ import annotations

from pathlib import Path

from inference_engine import OnnxExportSettings
from model_downloader import ModelDownloader

from .....settings import TopDownSettings
from ...loader import VitPoseLoader
from ...parameters import VitPoseParameters
from ..models import ExportedVitPoseModels
from .source import VitPoseOnnxSource


class VitPoseExporter:
    """
    Exports a ViTPose or ViTPose++ checkpoint to ONNX with a dynamic batch size, for ONNX Runtime or a Triton server.

    The expert of a ViTPose++ checkpoint is fixed in the exported model, so each expert is an export of its own.
    Cropping, normalization, flip test and decoding stay outside it and follow the settings that load it.
    """

    def export(
        self,
        settings: TopDownSettings,
        directory: Path,
        export_settings: OnnxExportSettings | None = None,
        *,
        model_downloader: ModelDownloader | None = None,
    ) -> ExportedVitPoseModels:
        """
        Export the checkpoint of ``settings``.

        The settings then load the export with ``directory`` as ``weights`` and the exported ``execution.runtime``.

        Parameters
        ----------
        settings : TopDownSettings
            Settings of a ``vitpose`` checkpoint; device and precision are ignored, the exported model is float32.
        directory : Path
            Directory to write; created when missing.
        export_settings : OnnxExportSettings | None
            Runtime to export for, with the names and serving options of Triton models; None exports for ONNX Runtime.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ExportedVitPoseModels
            Exported models, as recorded in ``directory``.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If local weights do not exist.
        ValueError
            If the settings are for another backend or their runtime is not ``PYTORCH``, the checkpoint predicts
            another number of keypoints than the layout, or the Triton model name is not a valid directory name.
        """
        parameters: object = settings.backend_parameters
        if not isinstance(parameters, VitPoseParameters):
            raise ValueError(f"only the vitpose backend has checkpoints to export. got {settings.backend.value}")
        settings.execution.check_exportable()
        downloader: ModelDownloader = ModelDownloader() if model_downloader is None else model_downloader
        # Loaded first, so that a refused export leaves no directory behind.
        source: VitPoseOnnxSource = VitPoseOnnxSource(
            settings=settings,
            parameters=parameters,
            network=VitPoseLoader.load_network(settings, parameters, downloader),
        )
        targets: OnnxExportSettings = OnnxExportSettings() if export_settings is None else export_settings
        return targets.exporter(directory, settings.weights.name).export_checkpoint(source)
