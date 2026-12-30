from __future__ import annotations

import math
from dataclasses import dataclass, field

from image_tools import CropAlignment

from ..rtmpose import RtmPoseScoreRule
from .architecture import Rtmw3dArchitecture


@dataclass(frozen=True, kw_only=True)
class Rtmw3dParameters:
    """
    Parameters of RTMW3D: the ``parameters`` section of ``TopDownSettings`` with ``backend: rtmw3d``.

    The checkpoints are OpenMMLab's, run with PyTorch, or exported once by ``Rtmw3dExporter`` and run with ONNX Runtime
    or Triton.

    Attributes
    ----------
    architecture : Rtmw3dArchitecture
        Size of the network, that of the checkpoint.
    simcc_split_ratio : float
        Column and row bins per input pixel, 2.0 for every checkpoint.
    simcc_score_rule : RtmPoseScoreRule
        How the best column and row scores combine into the score of a keypoint: ``minimum``, as mmpose evaluates. The
        depth scores do not enter it.
    depth_bin_count : int
        Number of depth bins, 576 for every checkpoint (``input_size`` 288 of the depth axis at split ratio 2).
    depth_range : float
        Depth in meters the bins reach before and behind the hips: ``z_range`` of mmpose's ``SimCC3DLabel``.
    input_alignment : CropAlignment
        How input pixels align with the crop region: ``standard``, as RTMW3D is trained. Another value than the
        trained one shifts keypoints by a fraction of an input pixel.

    Raises
    ------
    ValueError
        If a number is not positive and finite.
    """

    architecture: Rtmw3dArchitecture = field(default_factory=Rtmw3dArchitecture)
    simcc_split_ratio: float = 2.0
    simcc_score_rule: RtmPoseScoreRule = RtmPoseScoreRule.MINIMUM
    depth_bin_count: int = 576
    depth_range: float = 2.1744869
    input_alignment: CropAlignment = CropAlignment.STANDARD

    def __post_init__(self) -> None:
        values: tuple[float, ...] = (self.simcc_split_ratio, self.depth_bin_count, self.depth_range)
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError(
                "simcc_split_ratio, depth_bin_count and depth_range must be positive and finite. "
                + f"got {', '.join(str(value) for value in values)}"
            )
