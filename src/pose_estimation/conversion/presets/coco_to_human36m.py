from __future__ import annotations

from ...keypoints import COCO_17, HUMAN36M_17, CocoKeypoint, Human36mKeypoint
from ..derived_keypoint import DerivedKeypoint
from ..layout_conversion import LayoutConversion

COCO_TO_HUMAN36M: LayoutConversion = LayoutConversion.by_name(
    COCO_17,
    HUMAN36M_17,
    derived=(
        DerivedKeypoint(Human36mKeypoint.ROOT, (CocoKeypoint.LEFT_HIP, CocoKeypoint.RIGHT_HIP)),
        DerivedKeypoint(Human36mKeypoint.RIGHT_FOOT, (CocoKeypoint.RIGHT_ANKLE,)),
        DerivedKeypoint(Human36mKeypoint.LEFT_FOOT, (CocoKeypoint.LEFT_ANKLE,)),
        DerivedKeypoint(Human36mKeypoint.THORAX, (CocoKeypoint.LEFT_SHOULDER, CocoKeypoint.RIGHT_SHOULDER)),
        # Midpoint of the pelvis and the thorax, i.e. the mean of both hips and both shoulders.
        DerivedKeypoint(
            Human36mKeypoint.SPINE,
            (
                CocoKeypoint.LEFT_HIP,
                CocoKeypoint.RIGHT_HIP,
                CocoKeypoint.LEFT_SHOULDER,
                CocoKeypoint.RIGHT_SHOULDER,
            ),
        ),
        # COCO has neither the neck base nor the head top; mmpose's lifter pipeline stands in the nose and the
        # midpoint of the eyes, which is what lifters trained on its outputs expect.
        DerivedKeypoint(Human36mKeypoint.NECK_BASE, (CocoKeypoint.NOSE,), is_approximate=True),
        DerivedKeypoint(Human36mKeypoint.HEAD, (CocoKeypoint.LEFT_EYE, CocoKeypoint.RIGHT_EYE), is_approximate=True),
    ),
)
"""COCO-17 to Human3.6M-17, as mmpose ``convert_keypoint_definition`` does for 3D lifting."""
