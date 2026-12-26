from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from inference_engine import GraphRuntime, RuntimeKind, RuntimeSettings, TorchGraphRuntime, TorchRuntime
from license_kit import UseAssessment
from model_downloader import DownloadedModel

from ...lifting_normalization import LiftingNormalization
from ...parameter import LifterParameters
from .architecture import MotionBertArchitecture

if TYPE_CHECKING:
    from ...lifter import PoseLifter
    from ...settings import LifterSettings


@dataclass(frozen=True, kw_only=True)
class MotionBertParameters(LifterParameters):
    """
    Parameters of MotionBERT: the ``parameters`` section of ``LifterSettings`` with ``method: motionbert``.

    The fields of MotionBERT's ``configs/pose3d/*.yaml`` and ``infer_wild.py`` that decide how a checkpoint runs.

    Attributes
    ----------
    architecture : MotionBertArchitecture
        Shape of the network, which must match the checkpoint.
    normalization : LiftingNormalization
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
    normalization: LiftingNormalization = LiftingNormalization.BOUNDING_SQUARE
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
            ``pytorch`` only.
        """
        return frozenset({RuntimeKind.PYTORCH})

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

    def open_graph(self, model: DownloadedModel, runtime: RuntimeSettings) -> GraphRuntime:
        """
        Build the DSTformer, load the checkpoint strictly and run it with PyTorch.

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
        from .network import DSTformer, MotionBertCheckpoint

        shape: MotionBertArchitecture = self.architecture
        network: DSTformer = DSTformer(
            dim_feat=shape.dim_feat,
            dim_rep=shape.dim_rep,
            depth=shape.depth,
            num_heads=shape.num_heads,
            mlp_ratio=shape.mlp_ratio,
            max_length=shape.max_length,
        )
        network.load_state_dict(MotionBertCheckpoint.state(model.path), strict=True)
        return TorchGraphRuntime(
            network.eval(), TorchRuntime(runtime.device, runtime.precision), ("motion",), ("pose3d",)
        )

    def build_lifter(
        self, graph: GraphRuntime, use_assessment: UseAssessment | None, settings: LifterSettings
    ) -> PoseLifter:
        """
        Build the MotionBERT lifter of a loaded graph.

        Parameters
        ----------
        graph : GraphRuntime
            The graph.
        use_assessment : UseAssessment | None
            Assessment of the intended use of the weights, or None without a use policy.
        settings : LifterSettings
            The settings, for the fields every method shares.

        Returns
        -------
        PoseLifter
            The lifter.
        """
        from ...lifter import PoseLifter

        return PoseLifter(
            graph=graph,
            layout=settings.output_layout,
            normalization=self.normalization,
            is_flip_test=self.is_flip_test,
            is_root_relative=self.is_root_relative,
            clip_length=self.clip_length,
            max_batch_size=settings.max_batch_size,
            use_assessment=use_assessment,
        )
