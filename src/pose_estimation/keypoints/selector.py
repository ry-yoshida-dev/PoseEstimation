from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum

from .body_part import BodyPart

type KeypointSelector = BodyPart | IntEnum | Sequence[IntEnum]
"""Keypoints to select: a body part, one member of the layout's keypoint enum, or members in the order to return."""
