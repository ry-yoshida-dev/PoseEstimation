from __future__ import annotations

from dataclasses import dataclass

from inference_engine import GraphRuntime, RuntimeKind, RuntimeSettings, TorchGraphRuntime, TorchRuntime
from model_downloader import DownloadedModel

from .....keypoints import StandardLayout
from ...keypoint_decoder import KeypointDecoder
from ...parameter import TopDownParameters
from .expert import VitPoseExpert
from .heatmap_refinement import HeatmapRefinement
from .keypoint_decoder import HeatmapKeypointDecoder


@dataclass(frozen=True, kw_only=True)
class VitPoseParameters(TopDownParameters):
    """
    Parameters of ViTPose and ViTPose++: the ``parameters`` section of ``TopDownSettings`` with ``method: vitpose``.

    The checkpoint is loaded with transformers from safetensors and run with PyTorch; its unbiased heatmaps are
    decoded with a choice of DARK refinement.

    Attributes
    ----------
    config_path : str | None
        ``config.json`` of local weights; None for catalog weights, which bring their own.
    expert : VitPoseExpert
        Expert of ViTPose++ checkpoints, whose dataset's layout must be the layout of the settings; single-expert
        checkpoints are COCO models.
    heatmap_refinement : HeatmapRefinement
        ``dark`` locates keypoints between heatmap pixels, as the ViTPose paper was evaluated; ``none`` takes the
        highest pixel.
    dark_kernel_size : int
        Odd size of the kernel DARK smooths heatmaps with, 11 for heatmaps trained with sigma 2.

    Raises
    ------
    ValueError
        If ``config_path`` is blank or ``dark_kernel_size`` is not a positive odd integer.
    """

    config_path: str | None = None
    expert: VitPoseExpert = VitPoseExpert.COCO
    heatmap_refinement: HeatmapRefinement = HeatmapRefinement.DARK
    dark_kernel_size: int = 11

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
            ``pytorch`` only.
        """
        return frozenset({RuntimeKind.PYTORCH})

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
            A ``HeatmapKeypointDecoder`` with the configured refinement.
        """
        return HeatmapKeypointDecoder(refinement=self.heatmap_refinement, kernel_size=self.dark_kernel_size)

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
        from .graph import VitPoseGraph

        if not model.companion_paths:
            raise ValueError("ViTPose weights need their config.json; set config_path for local weights.")
        graph: VitPoseGraph = VitPoseGraph.load(model.path, model.companion_paths[0], self.expert.dataset_index)
        if graph.keypoint_count != layout.layout.size:
            raise ValueError(
                f"the checkpoint predicts {graph.keypoint_count} keypoints, "
                f"not the {layout.layout.size} of {layout.value}."
            )
        return TorchGraphRuntime(
            graph, TorchRuntime(runtime.device, runtime.precision), ("pixel_values",), ("heatmaps",)
        )
