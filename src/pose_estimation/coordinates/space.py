from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import FloatArray
from geometry.planar import Boxes2D

from ..keypoints import KeypointLayout


class CoordinateSpace[PointsT](ABC):
    """
    What the coordinates of a pose mean: pixels of an image or positions in 3D.

    A space is the typed counterpart of the coordinate axis of a pose array, so ``PoseBatch[ImageCoordinateSpace]``
    holds 2D image poses and ``PoseBatch[SpatialCoordinateSpace]`` 3D ones.

    Type Parameters
    ---------------
    PointsT
        Geometry point batch type that :meth:`to_points` returns.
    """

    @property
    @abstractmethod
    def dimension(self) -> int:
        """
        Number of coordinates per keypoint.

        Returns
        -------
        int
            D, the size of the last axis of coordinate arrays.
        """

    @abstractmethod
    def validate_layout(self, layout: KeypointLayout) -> None:
        """
        Check that the space can describe poses of a layout.

        Parameters
        ----------
        layout : KeypointLayout
            Layout of the poses.

        Raises
        ------
        ValueError
            If the space refers to something the layout lacks.
        """

    @abstractmethod
    def validate_boxes(self, boxes: Boxes2D[FloatArray]) -> None:
        """
        Check that person boxes can accompany poses in this space.

        Parameters
        ----------
        boxes : Boxes2D[FloatArray]
            Boxes of shape (N, 4) in any format.

        Raises
        ------
        ValueError
            If the space has no image plane for boxes.
        """

    @abstractmethod
    def to_points(self, coordinates: FloatArray) -> PointsT:
        """
        Wrap coordinates as a Geometry point batch.

        Parameters
        ----------
        coordinates : FloatArray
            Array of shape (M, D).

        Returns
        -------
        PointsT
            Points sharing the coordinate values.
        """
