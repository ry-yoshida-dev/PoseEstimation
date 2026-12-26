from __future__ import annotations

from ...keypoints import COCO_17, OPENPOSE_BODY_25
from ..layout_conversion import LayoutConversion

BODY25_TO_COCO: LayoutConversion = LayoutConversion.by_name(OPENPOSE_BODY_25, COCO_17)
"""OpenPose BODY_25 to COCO-17: every COCO keypoint exists in BODY_25 under the same name."""
