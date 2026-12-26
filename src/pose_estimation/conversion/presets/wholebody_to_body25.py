from __future__ import annotations

from ...keypoints import COCO_WHOLEBODY_133, OPENPOSE_BODY_25, Body25Keypoint, WholeBodyKeypoint
from ..derived_keypoint import DerivedKeypoint
from ..layout_conversion import LayoutConversion

WHOLEBODY_TO_BODY25: LayoutConversion = LayoutConversion.by_name(
    COCO_WHOLEBODY_133,
    OPENPOSE_BODY_25,
    derived=(
        DerivedKeypoint(Body25Keypoint.NECK, (WholeBodyKeypoint.LEFT_SHOULDER, WholeBodyKeypoint.RIGHT_SHOULDER)),
        DerivedKeypoint(Body25Keypoint.MID_HIP, (WholeBodyKeypoint.LEFT_HIP, WholeBodyKeypoint.RIGHT_HIP)),
    ),
)
"""COCO-WholeBody-133 to OpenPose BODY_25: body and feet copied, neck and mid-hip as midpoints."""
