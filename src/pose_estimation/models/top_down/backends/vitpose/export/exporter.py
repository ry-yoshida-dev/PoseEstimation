from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import torch
from inference_engine import GraphExporter, GraphExportSettings
from model_downloader import DownloadedModel, ModelDownloader

from ......weights import POSE_WEIGHTS
from ....settings import TopDownSettings
from ...parameters import TopDownParameters
from ..graph import VitPoseGraph
from ..keypoint_decoder import VitPoseKeypointDecoder
from ..parameters import VitPoseParameters
from .manifest import VitPoseExportManifest


class VitPoseExporter:
    """
    Exports a ViTPose or ViTPose++ checkpoint to ONNX with a dynamic batch size, for ONNX Runtime or a Triton server.

    The graph is ``VitPoseGraph``, the module PyTorch runs, from normalized crops of the settings' input size to
    heatmaps. The expert of a ViTPose++ checkpoint is fixed in it, so each expert is an export of its own. Cropping,
    normalization, flip test and decoding stay outside the graph and follow the settings that load it.
    """

    ROLE: ClassVar[str] = "estimator"
    BATCH_SIZE: ClassVar[int] = 2

    def export(
        self,
        settings: TopDownSettings,
        directory: Path,
        export_settings: GraphExportSettings | None = None,
        *,
        model_downloader: ModelDownloader | None = None,
    ) -> VitPoseExportManifest:
        """
        Export the checkpoint of ``settings``.

        The settings then load the export with ``directory`` as ``weights`` and the exported ``runtime``.

        Parameters
        ----------
        settings : TopDownSettings
            Settings of a ``vitpose`` checkpoint; ``device`` and ``precision`` are ignored, the graph is float32.
        directory : Path
            Directory to write; created when missing. A Triton model repository goes into its
            ``VitPoseExportManifest.TRITON_REPOSITORY_DIRECTORY``.
        export_settings : GraphExportSettings | None
            Runtime to export for, with the names and serving options of Triton models; None exports for ONNX Runtime.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        VitPoseExportManifest
            Manifest saved with the graph.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If local weights do not exist.
        ValueError
            If the settings are for another backend or their ``runtime`` is not ``PYTORCH``, the checkpoint predicts
            another number of keypoints than the layout, or the Triton model name is not a valid directory name.
        """
        parameters: TopDownParameters = settings.backend_parameters
        if not isinstance(parameters, VitPoseParameters):
            raise ValueError(
                f"{type(self).__name__} exports checkpoints of the vitpose backend. got {settings.backend.value}"
            )
        settings.check_exportable()
        model: DownloadedModel = (ModelDownloader() if model_downloader is None else model_downloader).resolve(
            POSE_WEIGHTS, settings.weights, licensing=settings.weights_license, companions=parameters.companions
        )
        graph: VitPoseGraph = parameters.load_graph(model, settings.layout)
        graphs: GraphExporter = (GraphExportSettings() if export_settings is None else export_settings).exporter(
            directory, settings.weights
        )
        name: str = graphs.export(
            self.ROLE,
            graph,
            {graph.INPUT_NAME: torch.zeros(self.BATCH_SIZE, 3, settings.input_height, settings.input_width)},
            (VitPoseKeypointDecoder.OUTPUT_NAME,),
        )
        manifest: VitPoseExportManifest = VitPoseExportManifest(
            runtime=graphs.runtime,
            source_weights=settings.weights,
            graph=name,
            expert=parameters.expert,
            keypoint_count=graph.keypoint_count,
            input_width=settings.input_width,
            input_height=settings.input_height,
        )
        manifest.write(directory)
        return manifest
