from __future__ import annotations

from enum import Enum


class PixelOrigin(Enum):
    """
    Where integer pixel coordinates sit within a pixel, which decides how a horizontal flip maps x.

    Attributes
    ----------
    PIXEL_CENTER : str
        Integer coordinates are pixel centers: the first pixel's center is x = 0 and the last one's is
        x = width - 1, so a flip maps x to ``width - 1 - x``. This is the convention of heatmap decoders such as
        mmpose.
    PIXEL_CORNER : str
        Coordinates are continuous with the image spanning [0, width]: the first pixel's center is x = 0.5, so a
        flip maps x to ``width - x``.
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

    def mirror_sum(self, width: float) -> float:
        """
        Sum of an x coordinate and its horizontal mirror.

        Parameters
        ----------
        width : float
            Image width in pixels.

        Returns
        -------
        float
            ``s`` such that the flip maps x to ``s - x``.
        """
        match self:
            case PixelOrigin.PIXEL_CENTER:
                return width - 1.0
            case PixelOrigin.PIXEL_CORNER:
                return width
