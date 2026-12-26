from __future__ import annotations

import math
from dataclasses import dataclass

from ...keypoints import BodyPart


@dataclass(frozen=True)
class PartScale:
    """
    Size factor for the edges and joints of one body part, such as thinner hands in a whole-body pose.

    The factor multiplies the reference length of the part's keypoints, so the size bounds of :class:`SizeRule`
    still apply. An edge takes the smaller factor of its two keypoints. A part covering every keypoint of a layout,
    such as the face of a standalone face layout, is not scaled: the reference already has its size.

    Attributes
    ----------
    part : BodyPart
        The body part; layouts that do not define it ignore the factor.
    scale : float
        Factor applied to the part's sizes.

    Raises
    ------
    ValueError
        If ``scale`` is not positive and finite.
    """

    part: BodyPart
    scale: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.scale) and self.scale > 0.0):
            raise ValueError(f"scale must be positive and finite. got {self.scale}")
