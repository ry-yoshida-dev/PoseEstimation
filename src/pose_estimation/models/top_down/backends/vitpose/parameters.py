from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from inference_engine import GraphRuntime, RuntimeKind, RuntimeSettings, TorchGraphRuntime, TorchRuntime
from model_downloader import DownloadedModel

from .....input_sampling import InputAlignment
from .....keypoints import StandardLayout
from ..keypoint_decoder import KeypointDecoder
from ..parameters import TopDownParameters
from .expert import VitPoseExpert
from .heatmap_refinement import VitPoseHeatmapRefinement
from .keypoint_decoder import VitPoseKeypointDecoder

if TYPE_CHECKING:
    from .export import VitPoseExportManifest
    from .graph import VitPoseGraph


@dataclass(frozen=True, kw_only=True)
class VitPoseParameters(TopDownParameters):
    """
    Parameters of ViTPose and ViTPose++: the ``parameters`` section of ``TopDownSettings`` with ``backend: vitpose``.

    The checkpoint is loaded with transformers from safetensors and run with PyTorch, or exported once by
    ``VitPoseExporter`` and run with ONNX Runtime or Triton; its unbiased heatmaps are decoded with a choice of DARK
    refinement.

    Attributes
    ----------
    config_path : str | None
        ``config.json`` of local weights; None for catalog weights, which bring their own. Exports do not read it.
    expert : VitPoseExpert
        Expert of ViTPose++ checkpoints, whose dataset's layout must be the layout of the settings; single-expert
        checkpoints are COCO models.
    heatmap_refinement : VitPoseHeatmapRefinement
        ``dark`` locates keypoints between heatmap pixels, as the ViTPose paper was evaluated; ``none`` takes the
        highest pixel.
    dark_kernel_size : int
        Odd size of the kernel DARK smooths heatmaps with, 11 for heatmaps trained with sigma 2.

    input_alignment : InputAlignment
        How input pixels align with the crop region: ``unbiased``, as ViTPose is trained. Another value than the
        trained one shifts keypoints by a fraction of an input pixel.

    Raises
    ------
    ValueError
        If ``config_path`` is blank or ``dark_kernel_size`` is not a positive odd integer.
    """

    config_path: str | None = None
    expert: VitPoseExpert = VitPoseExpert.COCO
    heatmap_refinement: VitPoseHeatmapRefinement = VitPoseHeatmapRefinement.DARK
    dark_kernel_size: int = 11
    input_alignment: InputAlignment = InputAlignment.UNBIASED

    def __post_init__(self) -> None:
        if self.config_path is not None and not self.config_path.strip():
            raise ValueError("config_path must not be blank.")
        if self.dark_kernel_size <= 0 or self.dark_kernel_size % 2 == 0:
            raise ValueError(f"dark_kernel_size must be a positive odd integer. got {self.dark_kernel_size}")

    @property
    def runtimes(self) -> frozenset[RuntimeKind]:
        """
        Runtimes ViTPose runs with.

        Returns
        -------
        frozenset[RuntimeKind]
            ``pytorch`` for checkpoints, ``onnx`` and ``triton`` for their exports.
        """
        return frozenset(RuntimeKind)

    @property
    def companions(self) -> tuple[str, ...]:
        """
        The ``config.json`` of local weights.

        Returns
        -------
        tuple[str, ...]
            ``(config_path,)``, or nothing for catalog weights.
        """
        return () if self.config_path is None else (self.config_path,)

    def check_layout(self, layout: StandardLayout) -> None:
        """
        Check that the expert's dataset annotates the layout of the settings.

        Parameters
        ----------
        layout : StandardLayout
            Layout of the settings.

        Raises
        ------
        ValueError
            If the expert predicts another keypoint set.
        """
        if self.expert.layout is not layout:
            raise ValueError(f"the {self.expert.value} expert predicts {self.expert.layout.value}, not {layout.value}.")

    def build_decoder(self, input_width: int, input_height: int) -> KeypointDecoder:
        """
        Build the heatmap decoder.

        Parameters
        ----------
        input_width : int
            Model input width in pixels.
        input_height : int
            Model input height in pixels.

        Returns
        -------
        KeypointDecoder
            A ``VitPoseKeypointDecoder`` with the configured refinement.
        """
        return VitPoseKeypointDecoder(
            refinement=self.heatmap_refinement,
            kernel_size=self.dark_kernel_size,
            input_alignment=self.input_alignment,
        )

    def load_graph(self, model: DownloadedModel, layout: StandardLayout) -> VitPoseGraph:
        """
        Load the checkpoint with transformers.

        Parameters
        ----------
        model : DownloadedModel
            ``model.safetensors`` with its ``config.json``.
        layout : StandardLayout
            Layout the checkpoint must predict.

        Returns
        -------
        VitPoseGraph
            The module of the configured expert, on the CPU in ``float32``.

        Raises
        ------
        ValueError
            If the ``config.json`` is missing, or the checkpoint predicts another number of keypoints than the layout.
        """
        from .graph import VitPoseGraph

        if not model.companion_paths:
            raise ValueError("ViTPose weights need their config.json; set config_path for local weights.")
        graph: VitPoseGraph = VitPoseGraph.load(model.path, model.companion_paths[0], self.expert.dataset_index)
        self._check_keypoint_count(graph.keypoint_count, layout)
        return graph

    def open_graph(self, model: DownloadedModel, runtime: RuntimeSettings, layout: StandardLayout) -> GraphRuntime:
        """
        Load the checkpoint with transformers and run it with PyTorch.

        Parameters
        ----------
        model : DownloadedModel
            ``model.safetensors`` with its ``config.json``.
        runtime : RuntimeSettings
            Device and precision.
        layout : StandardLayout
            Layout the checkpoint must predict.

        Returns
        -------
        GraphRuntime
            The model from ``pixel_values`` to ``heatmaps``.

        Raises
        ------
        ValueError
            If the ``config.json`` is missing, or the checkpoint predicts another number of keypoints than the layout.
        """
        graph: VitPoseGraph = self.load_graph(model, layout)
        return TorchGraphRuntime(
            graph,
            TorchRuntime(runtime.device, runtime.precision),
            (graph.INPUT_NAME,),
            (VitPoseKeypointDecoder.OUTPUT_NAME,),
        )

    def read_export(
        self, directory: Path, layout: StandardLayout, input_width: int, input_height: int
    ) -> VitPoseExportManifest:
        """
        Read the manifest ``VitPoseExporter`` wrote, checking that the settings describe the exported model.

        Parameters
        ----------
        directory : Path
            Export directory.
        layout : StandardLayout
            Layout the graph must predict.
        input_width : int
            Model input width in pixels.
        input_height : int
            Model input height in pixels.

        Returns
        -------
        VitPoseExportManifest
            Manifest of the export.

        Raises
        ------
        FileNotFoundError
            If the directory holds no ViTPose export.
        ValueError
            If the export is of another expert, number of keypoints or input size.
        """
        from .export import VitPoseExportManifest

        manifest: VitPoseExportManifest = VitPoseExportManifest.read(directory)
        if manifest.expert is not self.expert:
            raise ValueError(
                f"{directory} was exported with the {manifest.expert.value} expert, not {self.expert.value}."
            )
        self._check_keypoint_count(manifest.keypoint_count, layout)
        if (manifest.input_width, manifest.input_height) != (input_width, input_height):
            raise ValueError(
                f"{directory} takes crops of {manifest.input_width}x{manifest.input_height}, "
                + f"not {input_width}x{input_height}."
            )
        return manifest

    @staticmethod
    def _check_keypoint_count(count: int, layout: StandardLayout) -> None:
        if count != layout.layout.size:
            raise ValueError(
                f"the checkpoint predicts {count} keypoints, not the {layout.layout.size} of {layout.value}."
            )
