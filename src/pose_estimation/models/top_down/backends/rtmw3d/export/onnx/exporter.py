from __future__ import annotations

from pathlib import Path

from inference_engine import OnnxExportSettings
from model_downloader import ModelDownloader

from .....settings import TopDownSettings
from ...keypoint_decoder import Rtmw3dKeypointDecoder
from ...loader import Rtmw3dLoader
from ...parameters import Rtmw3dParameters
from ..models import ExportedRtmw3dModels
from .source import Rtmw3dOnnxSource


class Rtmw3dExporter:
    """
    Exports an RTMW3D checkpoint to ONNX with a dynamic batch size, for ONNX Runtime or a Triton server.

    Cropping, normalization, flip test and decoding stay outside the exported model and follow the settings that load
    it.
    """

    def export(
        self,
        settings: TopDownSettings,
        directory: Path,
        export_settings: OnnxExportSettings | None = None,
        *,
        model_downloader: ModelDownloader | None = None,
    ) -> ExportedRtmw3dModels:
        """
        Export the checkpoint of ``settings``.

        The settings then load the export with ``directory`` as ``weights`` and the exported ``execution.runtime``.

        Parameters
        ----------
        settings : TopDownSettings
            Settings of an ``rtmw3d`` checkpoint; device and precision are ignored, the exported model is float32.
        directory : Path
            Directory to write; created when missing.
        export_settings : OnnxExportSettings | None
            Runtime to export for, with the names and serving options of Triton models; None exports for ONNX Runtime.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ExportedRtmw3dModels
            Exported models, as recorded in ``directory``.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If local weights do not exist.
        RuntimeError
            If the checkpoint does not match the parameters, the layout or the input size.
        ValueError
            If the settings are for another backend or their runtime is not ``PYTORCH``, or the Triton model name is not
            a valid directory name.
        """
        parameters: object = settings.backend_parameters
        if not isinstance(parameters, Rtmw3dParameters):
            raise ValueError(f"only checkpoints of the rtmw3d backend are exported. got {settings.backend.value}")
        settings.execution.check_exportable()
        downloader: ModelDownloader = ModelDownloader() if model_downloader is None else model_downloader
        # Loaded first, so that a refused export leaves no directory behind.
        source: Rtmw3dOnnxSource = Rtmw3dOnnxSource(
            settings=settings,
            decoder=Rtmw3dKeypointDecoder(settings.input_width, settings.input_height, parameters),
            network=Rtmw3dLoader.load_network(settings, parameters, downloader),
        )
        targets: OnnxExportSettings = OnnxExportSettings() if export_settings is None else export_settings
        return targets.exporter(directory, settings.weights.name).export_checkpoint(source)
