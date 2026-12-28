from __future__ import annotations

from ...keypoints import COCO_17, COCO_WHOLEBODY_133
from ..layout import LayoutConverter

WHOLEBODY_TO_COCO: LayoutConverter = LayoutConverter.by_name(COCO_WHOLEBODY_133, COCO_17)
"""COCO-WholeBody-133 to COCO-17: the body block is COCO's."""
