from __future__ import annotations

import math
from dataclasses import dataclass

from image_tools import CropAlignment

from .score_rule import RtmPoseScoreRule


@dataclass(frozen=True, kw_only=True)
class RtmPoseParameters:
    """
    Parameters of RTMPose and its checkpoints for whole bodies, RTMW and DWPose.

    The ``parameters`` section of ``TopDownSettings`` with ``backend: rtmpose``. The models are OpenMMLab's ONNX
    exports, run with ONNX Runtime or Triton, whose SimCC vectors are decoded at their best bins.

    Attributes
    ----------
    simcc_split_ratio : float
        Bins per input pixel of the SimCC outputs, 2.0 for every RTMPose codec (``SimCCLabel(simcc_split_ratio=2.0)``).
    simcc_score_rule : RtmPoseScoreRule
        How the x and y peaks combine into a score: ``minimum`` as mmpose evaluates, ``mean`` as rtmlib does.
    input_alignment : CropAlignment
        How input pixels align with the crop region: ``standard``, as RTMPose is trained. Another value than the
        trained one shifts keypoints by a fraction of an input pixel.

    Raises
    ------
    ValueError
        If ``simcc_split_ratio`` is not positive and finite.
    """

    simcc_split_ratio: float = 2.0
    simcc_score_rule: RtmPoseScoreRule = RtmPoseScoreRule.MINIMUM
    input_alignment: CropAlignment = CropAlignment.STANDARD

    def __post_init__(self) -> None:
        if not (math.isfinite(self.simcc_split_ratio) and self.simcc_split_ratio > 0.0):
            raise ValueError(f"simcc_split_ratio must be positive and finite. got {self.simcc_split_ratio}")
