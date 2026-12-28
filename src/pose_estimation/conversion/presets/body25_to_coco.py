from __future__ import annotations

from ...keypoints import COCO_17, OPENPOSE_BODY_25
from ..layout import LayoutConverter

BODY25_TO_COCO: LayoutConverter = LayoutConverter.by_name(OPENPOSE_BODY_25, COCO_17)
"""OpenPose BODY_25 to COCO-17: every COCO keypoint exists in BODY_25 under the same name."""
