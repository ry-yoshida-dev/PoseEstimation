from __future__ import annotations

from enum import Enum


class PixelOrigin(Enum):
    """
    Whether pixel coordinates count from the center or the corner of the first pixel, for drawing on other sizes.

    Attributes
    ----------
    PIXEL_CENTER : str
        Integer coordinates are pixel centers: the first pixel's center is x = 0 and the last one's is
        x = width - 1. This is the convention of mmpose, and of the estimators of this package.
    PIXEL_CORNER : str
        Coordinates are continuous with the image spanning [0, width]: the first pixel's center is x = 0.5.
    """

    PIXEL_CENTER = "pixel_center"
    PIXEL_CORNER = "pixel_corner"

    @property
    def edge_offset(self) -> float:
        """
        Amount to add to a coordinate to measure it from the image's left or top edge instead.

        Returns
        -------
        float
            0.5 for ``PIXEL_CENTER``, whose first pixel's center lies half a pixel inside the image, and 0 for
            ``PIXEL_CORNER``.
        """
        match self:
            case PixelOrigin.PIXEL_CENTER:
                return 0.5
            case PixelOrigin.PIXEL_CORNER:
                return 0.0
