from __future__ import annotations

import math
from dataclasses import dataclass

from ...keypoints import BodyPart


@dataclass(frozen=True)
class PartScales:
    """
    Size factors of the edges and joints of the body parts with small details, such as thinner hands in a whole body.

    A factor multiplies the reference length of the part's keypoints, so the size bounds of :class:`SizeRule` still
    apply. An edge takes the smaller factor of its two keypoints, and a keypoint of several parts the smallest one. A
    part covering every keypoint of a layout, such as the face of a standalone face layout, is not scaled: the
    reference already has its size. Layouts that do not define a part ignore its factor.

    Attributes
    ----------
    head : float
        Factor of ``BodyPart.HEAD``.
    hands : float
        Factor of ``BodyPart.HANDS``.
    feet : float
        Factor of ``BodyPart.FEET``.
    face : float
        Factor of ``BodyPart.FACE``.

    Raises
    ------
    ValueError
        If a factor is not positive and finite.
    """

    head: float = 0.6
    hands: float = 0.35
    feet: float = 0.6
    face: float = 0.2

    def __post_init__(self) -> None:
        for part, scale in self.by_part().items():
            if not (math.isfinite(scale) and scale > 0.0):
                raise ValueError(f"the scale of {part.value} must be positive and finite. got {scale}")

    def by_part(self) -> dict[BodyPart, float]:
        """
        Factor of every scaled body part.

        Returns
        -------
        dict[BodyPart, float]
            The four factors.
        """
        return {
            BodyPart.HEAD: self.head,
            BodyPart.HANDS: self.hands,
            BodyPart.FEET: self.feet,
            BodyPart.FACE: self.face,
        }
