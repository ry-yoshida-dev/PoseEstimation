from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from inference_engine import GraphRuntime, RuntimeKind, RuntimeSettings, TorchGraphRuntime, TorchRuntime
from license_kit import UseAssessment
from model_downloader import DownloadedModel

from .architecture import MotionBertArchitecture
from .lifter import MotionBertLifter
from .normalization import MotionBertNormalization

if TYPE_CHECKING:
    from ...settings import LifterSettings
    from .export import MotionBertExportManifest
    from .network import DSTformer


@dataclass(frozen=True, kw_only=True)
class MotionBertParameters:
    """
    Parameters of MotionBERT: the ``parameters`` section of ``LifterSettings`` with ``backend: motionbert``.

    The fields of MotionBERT's ``configs/pose3d/*.yaml`` and ``infer_wild.py`` that decide how a checkpoint runs.

    Attributes
    ----------
    architecture : MotionBertArchitecture
        Shape of the network, which must match the checkpoint.
    normalization : MotionBertNormalization
        Normalization of the 2D input and scale of the 3D output.
    is_flip_test : bool
        Whether each clip is also lifted mirrored (``flip``), True in MotionBERT's configs.
    is_root_relative : bool
        Whether the root joint is set to the origin (``rootrel``): True for MotionBERT, False for MotionBERT-Lite.
    clip_length : int
        Frames per model call (``clip_len``), at most ``architecture.max_length``.

    Raises
    ------
    ValueError
        If ``clip_length`` does not lie in ``[1, architecture.max_length]``.
    """

    architecture: MotionBertArchitecture = field(default_factory=MotionBertArchitecture)
    normalization: MotionBertNormalization = MotionBertNormalization.BOUNDING_SQUARE
    is_flip_test: bool = True
    is_root_relative: bool = True
    clip_length: int = 243

    def __post_init__(self) -> None:
        if not 0 < self.clip_length <= self.architecture.max_length:
            raise ValueError(f"clip_length must lie in [1, {self.architecture.max_length}]. got {self.clip_length}")

    @property
    def runtimes(self) -> frozenset[RuntimeKind]:
        """
        Runtimes MotionBERT runs with.

        Returns
        -------
        frozenset[RuntimeKind]
            ``pytorch`` for checkpoints, ``onnx`` and ``triton`` for their exports.
        """
        return frozenset(RuntimeKind)

    def check_batch_size(self, max_batch_size: int) -> None:
        """
        Check that a model call holds a clip and, with the flip test, its mirror image.

        Parameters
        ----------
        max_batch_size : int
            Most clips per model call.

        Raises
        ------
        ValueError
            If ``max_batch_size`` is below 2 with the flip test or below 1.
        """
        if max_batch_size < (2 if self.is_flip_test else 1):
            raise ValueError(f"max_batch_size is too small. got {max_batch_size}")

    def load_network(self, model: DownloadedModel) -> DSTformer:
        """
        Build the DSTformer and load the checkpoint strictly.

        Parameters
        ----------
        model : DownloadedModel
            The MotionBERT checkpoint.

        Returns
        -------
        DSTformer
            The network, on the CPU in evaluation mode.

        Raises
        ------
        model_downloader.UnsafePickleError
            If the pickled checkpoint imports anything but data.
        RuntimeError
            If the checkpoint does not match ``architecture``.
        """
        from model_loader import StateDictLoader

        from .network import DSTformer

        shape: MotionBertArchitecture = self.architecture
        network: DSTformer = DSTformer(
            dim_feat=shape.dim_feat,
            dim_rep=shape.dim_rep,
            depth=shape.depth,
            num_heads=shape.num_heads,
            mlp_ratio=shape.mlp_ratio,
            max_length=shape.max_length,
        )
        checkpoint: StateDictLoader = StateDictLoader(state_key="model_pos", is_state_key_required=True)
        network.load_state_dict(checkpoint.load(model.path), strict=True)
        return network.eval()

    def open_graph(self, model: DownloadedModel, runtime: RuntimeSettings) -> GraphRuntime:
        """
        Load the checkpoint and run it with PyTorch.

        Parameters
        ----------
        model : DownloadedModel
            The MotionBERT checkpoint.
        runtime : RuntimeSettings
            Device and precision.

        Returns
        -------
        GraphRuntime
            The model from ``motion`` to ``pose3d``.

        Raises
        ------
        model_downloader.UnsafePickleError
            If the pickled checkpoint imports anything but data.
        RuntimeError
            If the checkpoint does not match ``architecture``.
        """
        network: DSTformer = self.load_network(model)
        return TorchGraphRuntime(
            network, TorchRuntime(runtime.device, runtime.precision), (network.INPUT_NAME,), (network.OUTPUT_NAME,)
        )

    def read_export(self, directory: Path) -> MotionBertExportManifest:
        """
        Read the manifest ``MotionBertExporter`` wrote, checking that the settings describe the exported network.

        Parameters
        ----------
        directory : Path
            Export directory.

        Returns
        -------
        MotionBertExportManifest
            Manifest of the export.

        Raises
        ------
        FileNotFoundError
            If the directory holds no MotionBERT export.
        ValueError
            If the exported network has another ``architecture``.
        """
        from .export import MotionBertExportManifest

        manifest: MotionBertExportManifest = MotionBertExportManifest.read(directory)
        if manifest.architecture != self.architecture:
            raise ValueError(f"{directory} was exported with {manifest.architecture}, not {self.architecture}.")
        return manifest

    def build_lifter(
        self, graph: GraphRuntime, use_assessment: UseAssessment | None, settings: LifterSettings
    ) -> MotionBertLifter:
        """
        Build the MotionBERT lifter of a loaded graph.

        Parameters
        ----------
        graph : GraphRuntime
            The graph.
        use_assessment : UseAssessment | None
            Assessment of the intended use of the weights, or None without a use policy.
        settings : LifterSettings
            The settings, for the fields every backend shares.

        Returns
        -------
        MotionBertLifter
            The lifter.
        """
        return MotionBertLifter(
            graph=graph,
            layout=settings.output_layout,
            normalization=self.normalization,
            is_flip_test=self.is_flip_test,
            is_root_relative=self.is_root_relative,
            clip_length=self.clip_length,
            max_batch_size=settings.max_batch_size,
            use_assessment=use_assessment,
        )
