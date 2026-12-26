from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from array_type import BoolArray, FloatArray, IndexArray


@dataclass(frozen=True, eq=False)
class PoseSelection:
    """
    Sub-arrays of a pose batch for some of its keypoints, such as one body part.

    Every array is read-only and indexed by person first and selected keypoint second, in the order of
    ``keypoints``.

    Parameters
    ----------
    keypoints : tuple[IntEnum, ...]
        Selected keypoints, M of them.
    indices : IndexArray
        Their indices in the layout, shape (M,).
    coordinates : FloatArray
        Shape (N, M, D).
    scores : FloatArray
        Shape (N, M).
    is_valid : BoolArray
        Shape (N, M).
    is_visible : BoolArray
        Shape (N, M).
    """

    keypoints: tuple[IntEnum, ...]
    indices: IndexArray
    coordinates: FloatArray
    scores: FloatArray
    is_valid: BoolArray
    is_visible: BoolArray
