from __future__ import annotations

from ...keypoints import COCO_17, OPENPOSE_BODY_25, Body25Keypoint, CocoKeypoint
from ..derived_keypoint import DerivedKeypoint
from ..layout_conversion import LayoutConversion

COCO_TO_BODY25: LayoutConversion = LayoutConversion.by_name(
    COCO_17,
    OPENPOSE_BODY_25,
    derived=(
        DerivedKeypoint(Body25Keypoint.NECK, (CocoKeypoint.LEFT_SHOULDER, CocoKeypoint.RIGHT_SHOULDER)),
        DerivedKeypoint(Body25Keypoint.MID_HIP, (CocoKeypoint.LEFT_HIP, CocoKeypoint.RIGHT_HIP)),
    ),
)
"""COCO-17 to OpenPose BODY_25: neck and mid-hip as midpoints; the six foot keypoints are missing."""
