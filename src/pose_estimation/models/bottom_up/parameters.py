from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class RtmoParameters:
    """
    Parameters of RTMO: the ``parameters`` section of ``BottomUpSettings``.

    RTMO's ONNX models end with non-maximum suppression that drops persons scoring below its own threshold
    (mmdeploy ``codebase_config.post_processing.score_threshold``, 0.05 in the ``detail.json`` of every catalog
    archive, read from the downloaded archives in December 2026, with ``iou_threshold`` 0.5 and ``keep_top_k`` 50) and
    pads each image's rows up to a fixed count with filler rows scoring below it, which can be permuted across the
    images of a batch. Only persons above ``score_threshold`` are kept, so it must not be below the model's threshold,
    or filler rows would pass as persons.

    Attributes
    ----------
    score_threshold : float
        Lowest person score kept, exclusive: 0.1 in RTMO's ``test_cfg`` (``score_thr``); at least
        ``nms_score_threshold``.
    nms_score_threshold : float
        Score threshold of the model's own suppression: 0.05, that of every catalog model; set it for local models
        exported with another ``post_processing.score_threshold``.
    fill_value : float
        Border value of the letterbox, 114 in ``BottomupResize(pad_val=(114, 114, 114))``.

    Raises
    ------
    ValueError
        If a threshold lies outside [0, 1], ``fill_value`` outside [0, 255] or ``score_threshold`` is below
        ``nms_score_threshold``.
    """

    score_threshold: float = 0.1
    nms_score_threshold: float = 0.05
    fill_value: float = 114.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.nms_score_threshold <= 1.0 or not 0.0 <= self.score_threshold <= 1.0:
            raise ValueError(f"thresholds must lie in [0, 1]. got {self.score_threshold}, {self.nms_score_threshold}")
        if not 0.0 <= self.fill_value <= 255.0:
            raise ValueError(f"fill_value must be a pixel value in [0, 255]. got {self.fill_value}")
        if self.score_threshold < self.nms_score_threshold:
            raise ValueError(
                f"score_threshold {self.score_threshold} is below the model's nms_score_threshold "
                + f"{self.nms_score_threshold}, under which the model pads its output with filler rows."
            )
