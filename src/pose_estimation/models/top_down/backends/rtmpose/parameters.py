from __future__ import annotations

from dataclasses import dataclass

from inference_engine import GraphRuntime, RuntimeKind, RuntimeSettings
from model_downloader import DownloadedModel

from .....input_sampling import InputAlignment
from .....keypoints import StandardLayout
from ..keypoint_decoder import KeypointDecoder
from ..parameters import TopDownParameters
from .keypoint_decoder import RtmPoseKeypointDecoder
from .score_rule import RtmPoseScoreRule


@dataclass(frozen=True, kw_only=True)
class RtmPoseParameters(TopDownParameters):
    """
    Parameters of RTMPose and its checkpoints for whole bodies, RTMW and DWPose.

    The ``parameters`` section of ``TopDownSettings`` with ``backend: rtmpose``. The models are OpenMMLab's ONNX
    exports, run with ONNX Runtime or Triton, whose SimCC vectors are decoded at their best bins.

    Attributes
    ----------
    simcc_split_ratio : float
        Bins per input pixel of the SimCC outputs, 2.0 for every RTMPose codec.
    simcc_score_rule : RtmPoseScoreRule
        How the x and y peaks combine into a score: ``minimum`` as mmpose evaluates, ``mean`` as rtmlib does.

    input_alignment : InputAlignment
        How input pixels align with the crop region: ``standard``, as RTMPose is trained. Another value than the
        trained one shifts keypoints by a fraction of an input pixel.

    Raises
    ------
    ValueError
        If ``simcc_split_ratio`` is not positive.
    """

    simcc_split_ratio: float = 2.0
    simcc_score_rule: RtmPoseScoreRule = RtmPoseScoreRule.MINIMUM
    input_alignment: InputAlignment = InputAlignment.STANDARD

    def __post_init__(self) -> None:
        if not self.simcc_split_ratio > 0.0:
            raise ValueError(f"simcc_split_ratio must be positive. got {self.simcc_split_ratio}")

    @property
    def runtimes(self) -> frozenset[RuntimeKind]:
        """
        Runtimes the ONNX graphs run with.

        Returns
        -------
        frozenset[RuntimeKind]
            ``onnx`` and ``triton``.
        """
        return frozenset({RuntimeKind.ONNX, RuntimeKind.TRITON})

    def build_decoder(self, input_width: int, input_height: int) -> KeypointDecoder:
        """
        Build the SimCC decoder.

        Parameters
        ----------
        input_width : int
            Model input width in pixels.
        input_height : int
            Model input height in pixels.

        Returns
        -------
        KeypointDecoder
            A ``RtmPoseKeypointDecoder`` with the configured split ratio and score rule.
        """
        return RtmPoseKeypointDecoder(
            input_width,
            input_height,
            split_ratio=self.simcc_split_ratio,
            score_rule=self.simcc_score_rule,
            input_alignment=self.input_alignment,
        )

    def open_graph(self, model: DownloadedModel, runtime: RuntimeSettings, layout: StandardLayout) -> GraphRuntime:
        """
        Open the ONNX graph with the configured runtime.

        Parameters
        ----------
        model : DownloadedModel
            The ``.onnx`` graph.
        runtime : RuntimeSettings
            Device, runtime and ONNX Runtime options.
        layout : StandardLayout
            Layout the graph predicts; its outputs are checked by the decoder.

        Returns
        -------
        GraphRuntime
            The graph from normalized crops to ``simcc_x`` and ``simcc_y``.
        """
        return runtime.open_graph(model.directory, model.path.name)
