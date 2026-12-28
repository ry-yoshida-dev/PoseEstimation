from __future__ import annotations

from ...keypoints import COCO_WHOLEBODY_133, FACE_68
from ..layout import LayoutConverter

WHOLEBODY_TO_FACE: LayoutConverter = LayoutConverter.by_name(COCO_WHOLEBODY_133, FACE_68)
"""COCO-WholeBody-133 to Face-68: the face block shares Face-68's names."""
