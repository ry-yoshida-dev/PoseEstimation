from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from array_type import BoolArray, FloatArray, IndexArray


@dataclass(frozen=True, eq=False)
class SelectedKeypoints:
    """
    Keypoints of one body part, or chosen ones, taken out of poses by ``Poses.select_keypoints``.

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
    relative_depths : FloatArray | None
        Shape (N, M), as in the poses; None when they have none.
    """

    keypoints: tuple[IntEnum, ...]
    indices: IndexArray
    coordinates: FloatArray
    scores: FloatArray
    is_valid: BoolArray
    relative_depths: FloatArray | None = None
