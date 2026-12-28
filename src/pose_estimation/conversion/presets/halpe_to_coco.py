from __future__ import annotations

from ...keypoints import COCO_17, HALPE_26
from ..layout import LayoutConverter

HALPE_TO_COCO: LayoutConverter = LayoutConverter.by_name(HALPE_26, COCO_17)
"""Halpe-26 to COCO-17: the first 17 Halpe keypoints are COCO's."""
