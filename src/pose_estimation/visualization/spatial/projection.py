from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from array_type import FloatArray

from .view import SpatialView


@dataclass(frozen=True, eq=False)
class ViewProjection:
    """
    Perspective camera of a view, set up so that it shows a whole scene.

    Scene points have the axes right, down and forward of the camera that took the image.

    Attributes
    ----------
    view : SpatialView
        Angles and image size.
    center : FloatArray
        Point in the middle of the image, shape (3,).
    radius : float
        Radius of the sphere around ``center`` that fits into the image.
    """

    MARGIN: ClassVar[float] = 1.08
    """Factor of the distance that leaves room for lines around the outermost keypoints."""

    view: SpatialView
    center: FloatArray
    radius: float

    @classmethod
    def around(cls, view: SpatialView, points: FloatArray) -> ViewProjection:
        """
        Set up the camera for some points.

        Parameters
        ----------
        view : SpatialView
            Angles and image size.
        points : FloatArray
            Finite scene points of shape (M, 3), at least one.

        Returns
        -------
        ViewProjection
            The camera.
        """
        center: FloatArray = (points.min(axis=0) + points.max(axis=0)) / 2.0
        radius: float = float(np.linalg.norm(points - center, axis=1).max())
        # A single point has no size of its own.
        return cls(view, center, radius if radius > 0.0 else 1.0)

    def project(self, points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """
        Project scene points into the image.

        Parameters
        ----------
        points : FloatArray
            Scene points of shape (..., 3).

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Pixels of shape (..., 2), with integers at pixel centers, and distances along the axis of the view of shape
            (...); points beside or behind the viewer have NaN pixels.
        """
        azimuth: float = math.radians(self.view.azimuth_degrees)
        elevation: float = math.radians(self.view.elevation_degrees)
        right: FloatArray = np.array([math.cos(azimuth), 0.0, math.sin(azimuth)])
        forward: FloatArray = np.array(
            [
                -math.sin(azimuth) * math.cos(elevation),
                math.sin(elevation),
                math.cos(azimuth) * math.cos(elevation),
            ]
        )
        rotation: FloatArray = np.stack((right, np.cross(forward, right), forward))
        half_angle: float = math.radians(self.view.field_of_view_degrees) / 2.0
        distance: float = self.MARGIN * self.radius / math.sin(half_angle)
        focal_length: float = min(self.view.width, self.view.height) / 2.0 / math.tan(half_angle)
        seen: FloatArray = (points - self.center) @ rotation.T
        depths: FloatArray = seen[..., 2] + distance
        in_front: FloatArray = np.where(depths > 0.0, depths, np.nan)
        middle: FloatArray = np.array([self.view.width, self.view.height], dtype=np.float64) / 2.0 - 0.5
        return seen[..., :2] / in_front[..., np.newaxis] * focal_length + middle, depths
