from __future__ import annotations

from pathlib import Path

from inference_engine import OnnxExportSettings
from model_downloader import ModelDownloader

from ...loader import LifterLoader
from ...settings import LifterSettings
from ..models import ExportedMotionBertModels
from .source import MotionBertOnnxSource


class MotionBertExporter:
    """
    Exports a MotionBERT checkpoint to ONNX, for ONNX Runtime or a Triton server.

    Normalization, clips, flip test and root handling stay outside the exported model and follow the settings that load
    it.
    """

    def export(
        self,
        settings: LifterSettings,
        directory: Path,
        export_settings: OnnxExportSettings | None = None,
        *,
        model_downloader: ModelDownloader | None = None,
    ) -> ExportedMotionBertModels:
        """
        Export the checkpoint of ``settings``.

        The settings then load the export with ``directory`` as ``weights`` and the exported ``execution.runtime``.

        Parameters
        ----------
        settings : LifterSettings
            Settings of a checkpoint; device and precision are ignored, the exported model is float32.
        directory : Path
            Directory to write; created when missing.
        export_settings : OnnxExportSettings | None
            Runtime to export for, with the names and serving options of Triton models; None exports for ONNX Runtime.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ExportedMotionBertModels
            Exported models, as recorded in ``directory``.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If local weights do not exist.
        model_downloader.UnsafePickleError
            If the pickled checkpoint imports anything but data.
        RuntimeError
            If the checkpoint does not match the architecture of the parameters.
        ValueError
            If the runtime of the settings is not ``PYTORCH``, or the Triton model name is not a valid directory name.
        """
        settings.execution.check_exportable()
        downloader: ModelDownloader = ModelDownloader() if model_downloader is None else model_downloader
        # Loaded first, so that a refused export leaves no directory behind.
        source: MotionBertOnnxSource = MotionBertOnnxSource(
            settings=settings, network=LifterLoader.load_network(settings, downloader)
        )
        targets: OnnxExportSettings = OnnxExportSettings() if export_settings is None else export_settings
        return targets.exporter(directory, settings.weights.name).export_checkpoint(source)
