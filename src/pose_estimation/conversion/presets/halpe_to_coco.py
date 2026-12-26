from __future__ import annotations

from ...keypoints import COCO_17, HALPE_26
from ..layout_conversion import LayoutConversion

HALPE_TO_COCO: LayoutConversion = LayoutConversion.by_name(HALPE_26, COCO_17)
"""Halpe-26 to COCO-17: the first 17 Halpe keypoints are COCO's."""
