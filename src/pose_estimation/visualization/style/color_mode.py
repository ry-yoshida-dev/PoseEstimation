from __future__ import annotations

from enum import Enum


class ColorMode(Enum):
    """
    What decides the color of skeleton edges, and of joints that are not colored by confidence.

    Attributes
    ----------
    BY_SIDE : str
        The body side, from the layout's keypoint names, so left and right limbs never get confused.
    BY_INSTANCE : str
        The person: one palette color per track id, or per row when the batch has no track ids.
    BY_BODY_PART : str
        The most specific body part of the layout containing the edge or joint, such as a finger or the jawline,
        with the palette color of that part.
    """

    BY_SIDE = "by_side"
    BY_INSTANCE = "by_instance"
    BY_BODY_PART = "by_body_part"
