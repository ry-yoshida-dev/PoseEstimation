from __future__ import annotations

from ...keypoints import COCO_17, COCO_WHOLEBODY_133
from ..layout_conversion import LayoutConversion

WHOLEBODY_TO_COCO: LayoutConversion = LayoutConversion.by_name(COCO_WHOLEBODY_133, COCO_17)
"""COCO-WholeBody-133 to COCO-17: the body block is COCO's."""
