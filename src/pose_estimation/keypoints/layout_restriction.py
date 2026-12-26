from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from array_type import IndexArray

if TYPE_CHECKING:
    from .layout import KeypointLayout


@dataclass(frozen=True, eq=False)
class LayoutRestriction:
    """
    Which keypoints of a whole format a layout narrowed to body parts keeps, for estimators to narrow results.

    Attributes
    ----------
    full : KeypointLayout
        The whole layout of the format.
    indices : IndexArray
        Ascending index in ``full`` of each keypoint of the restricted layout, read-only, shape (M,).
    """

    full: KeypointLayout
    indices: IndexArray
