from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray
from geometry.planar import Points2D

from ...keypoints import KeypointLayout
from ..coordinate_space import CoordinateSpace
from ..pixel_origin import PixelOrigin


@dataclass(frozen=True)
class ImageCoordinateSpace(CoordinateSpace[Points2D]):
    """
    Pixel coordinates (x, y) of one image: x to the right, y downwards, origin at the top-left.

    Parameters
    ----------
    width : float
        Image width in pixels.
    height : float
        Image height in pixels.
    pixel_origin : PixelOrigin
        Where integer coordinates sit within a pixel, which decides the horizontal flip.

    Raises
    ------
    ValueError
        If the size is not positive and finite.
    """

    width: float
    height: float
    pixel_origin: PixelOrigin = PixelOrigin.PIXEL_CENTER

    def __post_init__(self) -> None:
        if not (np.isfinite(self.width) and np.isfinite(self.height) and self.width > 0 and self.height > 0):
            raise ValueError(f"Image size must be positive and finite, got {self.width} x {self.height}.")

    @property
    def dimension(self) -> int:
        """
        Number of coordinates per keypoint.

        Returns
        -------
        int
            2.
        """
        return 2

    def mirror(self, coordinates: FloatArray) -> FloatArray:
        """
        Flip coordinates horizontally across the image's vertical center line.

        Parameters
        ----------
        coordinates : FloatArray
            Array of shape (..., 2).

        Returns
        -------
        FloatArray
            New array with x mapped to ``pixel_origin.mirror_sum(width) - x``.
        """
        mirrored: FloatArray = coordinates.copy()
        mirrored[..., 0] = self.pixel_origin.mirror_sum(self.width) - coordinates[..., 0]
        return mirrored

    def validate_layout(self, layout: KeypointLayout) -> None:
        """
        Accept every layout; image coordinates refer to no keypoint.

        Parameters
        ----------
        layout : KeypointLayout
            Layout of the poses.
        """

    def validate_boxes(self, boxes: FloatArray) -> None:
        """
        Accept boxes; they live in the same image plane.

        Parameters
        ----------
        boxes : FloatArray
            Boxes of shape (N, 4) as x1, y1, x2, y2.
        """

    def mirror_boxes(self, boxes: FloatArray) -> FloatArray:
        """
        Flip boxes horizontally with the same reflection as the keypoints.

        Parameters
        ----------
        boxes : FloatArray
            Boxes of shape (N, 4) as x1, y1, x2, y2.

        Returns
        -------
        FloatArray
            Mirrored boxes; the flipped right edge becomes the new left edge.
        """
        mirror_sum: float = self.pixel_origin.mirror_sum(self.width)
        mirrored: FloatArray = boxes.copy()
        mirrored[:, 0] = mirror_sum - boxes[:, 2]
        mirrored[:, 2] = mirror_sum - boxes[:, 0]
        return mirrored

    def to_points(self, coordinates: FloatArray) -> Points2D:
        """
        Wrap coordinates as Geometry 2D points.

        Parameters
        ----------
        coordinates : FloatArray
            Array of shape (M, 2).

        Returns
        -------
        Points2D
            Points in pixel coordinates.
        """
        return Points2D(value=coordinates)
