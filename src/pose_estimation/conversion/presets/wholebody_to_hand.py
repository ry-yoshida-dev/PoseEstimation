from __future__ import annotations

from ...keypoints import COCO_WHOLEBODY_133, HAND_21, HandKeypoint, WholeBodyKeypoint
from ..derived_keypoint import DerivedKeypoint
from ..layout_conversion import LayoutConversion

WHOLEBODY_TO_LEFT_HAND: LayoutConversion = LayoutConversion(
    source=COCO_WHOLEBODY_133,
    target=HAND_21,
    rules=tuple(
        DerivedKeypoint(keypoint, (WholeBodyKeypoint["LEFT_HAND_" + keypoint.name],)) for keypoint in HandKeypoint
    ),
)
"""COCO-WholeBody-133 to Hand-21, taking the subject's left hand."""

WHOLEBODY_TO_RIGHT_HAND: LayoutConversion = LayoutConversion(
    source=COCO_WHOLEBODY_133,
    target=HAND_21,
    rules=tuple(
        DerivedKeypoint(keypoint, (WholeBodyKeypoint["RIGHT_HAND_" + keypoint.name],)) for keypoint in HandKeypoint
    ),
)
"""COCO-WholeBody-133 to Hand-21, taking the subject's right hand."""
