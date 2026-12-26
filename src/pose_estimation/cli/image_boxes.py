from dataclasses import dataclass

from array_type import FloatArray
from geometry import Box2DFormat


@dataclass(frozen=True)
class ImageBoxes:
    """
    Person boxes of one image, which ``BoxFiles`` reads and ``pose-estimate`` hands to a top-down estimator.

    Attributes
    ----------
    values : FloatArray
        Boxes in ``box_format``, shape (N, 4).
    box_format : Box2DFormat
        Format the file states.
    scores : FloatArray
        Detection score of each box, NaN where the file has none, shape (N,).
    """

    values: FloatArray
    box_format: Box2DFormat
    scores: FloatArray
