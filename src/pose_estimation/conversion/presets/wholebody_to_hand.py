from __future__ import annotations

from ...keypoints import COCO_WHOLEBODY_133, HAND_21, HandKeypoint, Side, WholeBodyKeypoint
from ..derived_keypoint import DerivedKeypoint
from ..layout import LayoutConverter


def _hand_converter(side: Side) -> LayoutConverter:
    return LayoutConverter(
        source=COCO_WHOLEBODY_133,
        target=HAND_21,
        rules=tuple(
            DerivedKeypoint(keypoint, (WholeBodyKeypoint[f"{side.name}_HAND_{keypoint.name}"],))
            for keypoint in HandKeypoint
        ),
    )


WHOLEBODY_TO_LEFT_HAND: LayoutConverter = _hand_converter(Side.LEFT)
"""COCO-WholeBody-133 to Hand-21, taking the subject's left hand."""

WHOLEBODY_TO_RIGHT_HAND: LayoutConverter = _hand_converter(Side.RIGHT)
"""COCO-WholeBody-133 to Hand-21, taking the subject's right hand."""
