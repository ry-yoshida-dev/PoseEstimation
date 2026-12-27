from dataclasses import dataclass

from array_type import FloatArray
from geometry import Boxes2D


@dataclass(frozen=True)
class ImageBoxes:
    """
    Person boxes of one image, which ``BoxFiles`` reads and ``pose-estimate`` hands to a top-down estimator.

    Attributes
    ----------
    boxes : Boxes2D[FloatArray]
        Boxes in the format the file states, shape (N, 4).
    scores : FloatArray
        Detection score of each box, NaN where the file has none, shape (N,).
    """

    boxes: Boxes2D[FloatArray]
    scores: FloatArray
