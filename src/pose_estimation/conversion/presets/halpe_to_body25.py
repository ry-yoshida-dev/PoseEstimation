from __future__ import annotations

from ...keypoints import HALPE_26, OPENPOSE_BODY_25, Body25Keypoint, HalpeKeypoint
from ..derived_keypoint import DerivedKeypoint
from ..layout_conversion import LayoutConversion

HALPE_TO_BODY25: LayoutConversion = LayoutConversion.by_name(
    HALPE_26,
    OPENPOSE_BODY_25,
    derived=(DerivedKeypoint(Body25Keypoint.MID_HIP, (HalpeKeypoint.HIP,)),),
)
"""Halpe-26 to OpenPose BODY_25: every BODY_25 keypoint has a Halpe counterpart, including neck, mid-hip and feet."""
