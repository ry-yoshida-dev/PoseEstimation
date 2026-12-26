from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray

from ..poses import ImageCoordinateSpace


@dataclass(frozen=True)
class PixelMapping:
    """
    Mapping from the pixel coordinates of a pose space to the pixel centers of the image drawn on.

    Poses estimated on one image size can be drawn on another, such as a full-resolution frame, and coordinates
    whose integers are pixel corners land on the right pixels of a canvas whose integers are pixel centers.

    Attributes
    ----------
    scale_x : float
        Canvas pixels per pose-space pixel horizontally.
    scale_y : float
        Canvas pixels per pose-space pixel vertically.
    edge_offset : float
        Offset from pose coordinates to coordinates measured from the image's top-left corner.
    """

    scale_x: float
    scale_y: float
    edge_offset: float

    @staticmethod
    def between(space: ImageCoordinateSpace, width: int, height: int) -> PixelMapping:
        """
        Build the mapping from a pose space onto an image of the given size.

        Parameters
        ----------
        space : ImageCoordinateSpace
            Space of the pose coordinates.
        width : int
            Width in pixels of the image drawn on.
        height : int
            Height in pixels of the image drawn on.

        Returns
        -------
        PixelMapping
            The mapping; the identity when the sizes agree and integers are pixel centers.
        """
        return PixelMapping(
            scale_x=width / space.width,
            scale_y=height / space.height,
            edge_offset=space.pixel_origin.edge_offset,
        )

    def points(self, coordinates: FloatArray) -> FloatArray:
        """
        Map points to canvas pixel centers.

        Parameters
        ----------
        coordinates : FloatArray
            Points as (x, y), shape (..., 2).

        Returns
        -------
        FloatArray
            Mapped points of the same shape; NaN stays NaN.
        """
        scale: FloatArray = np.asarray([self.scale_x, self.scale_y], dtype=np.float64)
        return (np.asarray(coordinates, dtype=np.float64) + self.edge_offset) * scale - 0.5

    def boxes(self, boxes: FloatArray) -> FloatArray:
        """
        Map boxes to canvas pixel centers.

        Parameters
        ----------
        boxes : FloatArray
            Boxes as (x1, y1, x2, y2), shape (N, 4).

        Returns
        -------
        FloatArray
            Mapped boxes, shape (N, 4); NaN stays NaN.
        """
        return self.points(np.asarray(boxes, dtype=np.float64).reshape(-1, 2, 2)).reshape(-1, 4)
