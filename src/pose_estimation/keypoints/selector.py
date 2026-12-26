from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum

from .body_part import BodyPart

type KeypointReference = IntEnum | str
"""One keypoint, as a member of the layout's keypoint enum or as its snake_case name."""

type KeypointSelector = BodyPart | KeypointReference | Sequence[KeypointReference]
"""Keypoints to select: a body part, one keypoint, or keypoints in the order to return them."""
