from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray, NumericArray
from geometry.planar import Boxes2D, Points2D

from ...keypoints import KeypointLayout
from ..pixel_origin import PixelOrigin
from ..space import CoordinateSpace


@dataclass(frozen=True)
class ImageCoordinateSpace(CoordinateSpace[Points2D]):
    """
    Says that pose coordinates are pixels (x, y) of an image of a known size, for estimators and the visualizer.

    x points to the right and y downwards, from the top-left of the image.

    Parameters
    ----------
    width : float
        Image width in pixels.
    height : float
        Image height in pixels.
    pixel_origin : PixelOrigin
        Where integer coordinates sit within a pixel.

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

    @classmethod
    def of_sizes(cls, sizes: NumericArray) -> tuple[ImageCoordinateSpace, ...]:
        """
        Spaces of several images, one each, as a batch of poses holds them.

        Parameters
        ----------
        sizes : NumericArray
            (width, height) of each image in pixels, shape (B, 2), such as ``image_container.ImageBatch.sizes``.

        Returns
        -------
        tuple[ImageCoordinateSpace, ...]
            B spaces whose integer coordinates are pixel centers, the convention of every estimator here.
        """
        return tuple(cls(width=float(width), height=float(height)) for width, height in sizes)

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

    def validate_layout(self, layout: KeypointLayout) -> None:
        """
        Accept every layout; image coordinates refer to no keypoint.

        Parameters
        ----------
        layout : KeypointLayout
            Layout of the poses.
        """

    def validate_boxes(self, boxes: Boxes2D[FloatArray]) -> None:
        """
        Accept boxes; they live in the same image plane.

        Parameters
        ----------
        boxes : Boxes2D[FloatArray]
            Boxes of shape (N, 4) in any format.
        """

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
