from __future__ import annotations

from ...keypoints import COCO_WHOLEBODY_133, HAND_21, HandKeypoint, Side, WholeBodyKeypoint
from ..derived_keypoint import DerivedKeypoint
from ..layout import LayoutConversion


def _hand_conversion(side: Side) -> LayoutConversion:
    return LayoutConversion(
        source=COCO_WHOLEBODY_133,
        target=HAND_21,
        rules=tuple(
            DerivedKeypoint(keypoint, (WholeBodyKeypoint[f"{side.name}_HAND_{keypoint.name}"],))
            for keypoint in HandKeypoint
        ),
    )


WHOLEBODY_TO_LEFT_HAND: LayoutConversion = _hand_conversion(Side.LEFT)
"""COCO-WholeBody-133 to Hand-21, taking the subject's left hand."""

WHOLEBODY_TO_RIGHT_HAND: LayoutConversion = _hand_conversion(Side.RIGHT)
"""COCO-WholeBody-133 to Hand-21, taking the subject's right hand."""
