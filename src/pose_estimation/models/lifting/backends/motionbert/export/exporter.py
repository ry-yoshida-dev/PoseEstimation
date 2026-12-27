from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import torch
from inference_engine import GraphExporter, GraphExportSettings
from model_downloader import DownloadedModel, ModelDownloader

from ......weights import POSE_WEIGHTS
from ....settings import LifterSettings
from ..lifter import MotionBertLifter
from ..network import DSTformer
from ..parameters import MotionBertParameters
from .manifest import MotionBertExportManifest


class MotionBertExporter:
    """
    Exports a MotionBERT checkpoint to ONNX, for ONNX Runtime or a Triton server.

    The graph is ``DSTformer``, the module PyTorch runs, from normalized clips to 3D joints. Its number of clips and
    of frames per clip are dynamic, since the last clip of a track is shorter than the others and never padded.
    Normalization, clips, flip test and root handling stay outside the graph and follow the settings that load it.
    """

    ROLE: ClassVar[str] = "lifter"
    CLIP_COUNT: ClassVar[int] = 2
    FRAME_COUNT: ClassVar[int] = 3
    FRAME_AXIS: ClassVar[str] = "frames"

    def export(
        self,
        settings: LifterSettings,
        directory: Path,
        export_settings: GraphExportSettings | None = None,
        *,
        model_downloader: ModelDownloader | None = None,
    ) -> MotionBertExportManifest:
        """
        Export the checkpoint of ``settings``.

        The settings then load the export with ``directory`` as ``weights`` and the exported ``runtime``.

        Parameters
        ----------
        settings : LifterSettings
            Settings of a ``motionbert`` checkpoint; ``device`` and ``precision`` are ignored, the graph is float32.
        directory : Path
            Directory to write; created when missing. A Triton model repository goes into its
            ``MotionBertExportManifest.TRITON_REPOSITORY_DIRECTORY``.
        export_settings : GraphExportSettings | None
            Runtime to export for, with the names and serving options of Triton models; None exports for ONNX Runtime.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        MotionBertExportManifest
            Manifest saved with the graph.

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
            If the ``runtime`` of the settings is not ``PYTORCH``, or the Triton model name is not a valid directory
            name.
        """
        settings.check_exportable()
        parameters: MotionBertParameters = settings.backend_parameters
        model: DownloadedModel = (ModelDownloader() if model_downloader is None else model_downloader).resolve(
            POSE_WEIGHTS, settings.weights, licensing=settings.weights_license
        )
        network: DSTformer = parameters.load_network(model)
        graphs: GraphExporter = (GraphExportSettings() if export_settings is None else export_settings).exporter(
            directory, settings.weights
        )
        joints: int = MotionBertLifter.LAYOUT.layout.size
        name: str = graphs.export(
            self.ROLE,
            network,
            {network.INPUT_NAME: torch.zeros(self.CLIP_COUNT, self.FRAME_COUNT, joints, 3)},
            (network.OUTPUT_NAME,),
            {network.INPUT_NAME: {0: graphs.BATCH_AXIS, 1: self.FRAME_AXIS}},
        )
        manifest: MotionBertExportManifest = MotionBertExportManifest(
            runtime=graphs.runtime,
            source_weights=settings.weights,
            graph=name,
            architecture=parameters.architecture,
        )
        manifest.write(directory)
        return manifest
