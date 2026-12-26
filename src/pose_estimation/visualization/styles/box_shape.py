from __future__ import annotations

from enum import Enum


class BoxShape(Enum):
    """
    How a person box is drawn.

    Attributes
    ----------
    RECTANGLE : str
        The full outline.
    CORNERS : str
        Only the four corners, as brackets, which frame the person without hiding the image along the edges.
    """

    RECTANGLE = "rectangle"
    CORNERS = "corners"
