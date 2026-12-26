from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from inference_engine import RuntimeKind

from .....runtime import LoadedGraph
from .....weights import PoseWeightsCatalog
from ...parameter import BottomUpParameters

if TYPE_CHECKING:
    from ...estimator import BottomUpPoseEstimator
    from ...settings import BottomUpSettings


@dataclass(frozen=True, kw_only=True)
class RtmoParameters(BottomUpParameters):
    """
    Parameters of RTMO: the ``parameters`` section of ``BottomUpSettings`` with ``method: rtmo``.

    RTMO's ONNX graphs end with non-maximum suppression that drops persons scoring below its own threshold
    (mmdeploy ``codebase_config.post_processing.score_threshold``, 0.05 in every catalog graph's ``detail.json``) and
    pads each image's rows up to a fixed count with filler rows scoring below it, which can be permuted across the
    images of a batch. Only persons above ``score_threshold`` are kept, so it must not be below the graph's threshold,
    or filler rows would pass as persons.

    Attributes
    ----------
    score_threshold : float
        Lowest person score kept, exclusive: 0.1 in RTMO's ``test_cfg`` (``score_thr``); at least
        ``nms_score_threshold``.
    nms_score_threshold : float
        Score threshold of the graph's own suppression. Catalog weights record theirs and must match it; set it for
        local graphs exported with another ``post_processing.score_threshold``.
    fill_value : float
        Border value of the letterbox, 114 in ``BottomupResize(pad_val=(114, 114, 114))``.

    Raises
    ------
    ValueError
        If a threshold lies outside [0, 1] or ``score_threshold`` is below ``nms_score_threshold``.
    """

    score_threshold: float = 0.1
    nms_score_threshold: float = 0.05
    fill_value: float = 114.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.nms_score_threshold <= 1.0 or not 0.0 <= self.score_threshold <= 1.0:
            raise ValueError(f"thresholds must lie in [0, 1]. got {self.score_threshold}, {self.nms_score_threshold}")
        if self.score_threshold < self.nms_score_threshold:
            raise ValueError(
                f"score_threshold {self.score_threshold} is below the graph's nms_score_threshold "
                + f"{self.nms_score_threshold}, under which the graph pads its output with filler rows."
            )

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

    def check_weights(self, weights: str) -> None:
        """
        Check ``nms_score_threshold`` against the threshold the catalog records for the weights.

        Parameters
        ----------
        weights : str
            Catalog name or local path of the weights; local graphs are not checked.

        Raises
        ------
        ValueError
            If catalog weights record another threshold.
        """
        if not PoseWeightsCatalog.contains(weights):
            return
        recorded: float | None = PoseWeightsCatalog.nms_score_threshold(weights)
        if recorded != self.nms_score_threshold:
            raise ValueError(
                f"{weights} suppresses persons below {recorded} inside its graph. got nms_score_threshold "
                + f"{self.nms_score_threshold}"
            )

    def build_estimator(self, loaded: LoadedGraph, settings: BottomUpSettings) -> BottomUpPoseEstimator:
        """
        Build the RTMO estimator of a loaded graph.

        Parameters
        ----------
        loaded : LoadedGraph
            The graph and the use assessment of its weights.
        settings : BottomUpSettings
            The settings, for the fields every method shares.

        Returns
        -------
        BottomUpPoseEstimator
            The estimator, keeping persons above ``score_threshold``.
        """
        from ...estimator import BottomUpPoseEstimator

        return BottomUpPoseEstimator(
            graph=loaded.graph,
            layout=settings.layout.layout,
            input_width=settings.input_width,
            input_height=settings.input_height,
            normalization=settings.pixels,
            score_threshold=self.score_threshold,
            nms_score_threshold=self.nms_score_threshold,
            sampler=settings.sampler,
            fill_value=self.fill_value,
            max_batch_size=settings.max_batch_size,
            use_assessment=loaded.use_assessment,
        )
