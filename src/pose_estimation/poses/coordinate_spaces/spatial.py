from __future__ import annotations

from dataclasses import dataclass, field

from array_type import FloatArray
from cartesian_axis import CartesianCoordinateSystem, SoftwareCoordinateSystem
from geometry.spatial import Points3D
from units import LengthUnit, MetricPrefix

from ...keypoints import KeypointLayout
from ..coordinate_space import CoordinateSpace
from ..spatial_reference import SpatialReference


def _opencv_camera_system() -> CartesianCoordinateSystem:
    return SoftwareCoordinateSystem.OPENCV.coordinate_system


@dataclass(frozen=True)
class SpatialCoordinateSpace(CoordinateSpace[Points3D]):
    """
    3D coordinates (x, y, z) with an explicit origin, axis convention and length unit.

    The axis convention is a CartesianAxis3D system, which says which axis points right, up and forward and the
    handedness; the default is OpenCV's camera convention (x right, y down, z forward, right-handed).

    Parameters
    ----------
    reference : SpatialReference
        What the origin is attached to.
    coordinate_system : CartesianCoordinateSystem
        Axis convention.
    length_unit : LengthUnit | None
        Unit of the coordinates, or None when they are unitless, such as lifter outputs normalized by image size.
    length_prefix : MetricPrefix
        SI prefix of ``length_unit``, such as ``MILLI`` for millimeters; only the meter takes one.
    root_name : str | None
        Name of the root keypoint of a root-relative space, if known.

    Raises
    ------
    ValueError
        If a prefix is given without the meter, or a root name without a root-relative reference.
    """

    reference: SpatialReference = SpatialReference.CAMERA
    coordinate_system: CartesianCoordinateSystem = field(default_factory=_opencv_camera_system)
    length_unit: LengthUnit | None = LengthUnit.M
    length_prefix: MetricPrefix = MetricPrefix.NONE
    root_name: str | None = None

    def __post_init__(self) -> None:
        if self.length_prefix is not MetricPrefix.NONE and self.length_unit is not LengthUnit.M:
            raise ValueError(f"Only the meter takes a prefix, got {self.length_prefix} with {self.length_unit}.")
        if self.root_name is not None and self.reference is not SpatialReference.ROOT_RELATIVE:
            raise ValueError(f"A root keypoint only applies to root-relative coordinates, not {self.reference}.")

    @property
    def dimension(self) -> int:
        """
        Number of coordinates per keypoint.

        Returns
        -------
        int
            3.
        """
        return 3

    def mirror(self, coordinates: FloatArray) -> FloatArray:
        """
        Reflect coordinates across the plane through the origin orthogonal to the right axis.

        In a camera space this matches flipping the image about the principal point; in a root-relative space it
        mirrors each pose about its root.

        Parameters
        ----------
        coordinates : FloatArray
            Array of shape (..., 3).

        Returns
        -------
        FloatArray
            New array with the right-axis coordinate negated.
        """
        axis: int = self.coordinate_system.right.to_index
        mirrored: FloatArray = coordinates.copy()
        mirrored[..., axis] = -coordinates[..., axis]
        return mirrored

    def validate_layout(self, layout: KeypointLayout) -> None:
        """
        Check that the layout has the root keypoint, if one is named.

        Parameters
        ----------
        layout : KeypointLayout
            Layout of the poses.

        Raises
        ------
        ValueError
            If ``root_name`` is not a keypoint of the layout.
        """
        if self.root_name is not None and self.root_name not in layout.names:
            raise ValueError(f"Root keypoint {self.root_name!r} is not in layout {layout.name!r}.")

    def validate_boxes(self, boxes: FloatArray) -> None:
        """
        Reject boxes: they are image-plane quantities, and a 3D space has no image plane.

        Parameters
        ----------
        boxes : FloatArray
            Boxes of shape (N, 4).

        Raises
        ------
        ValueError
            Always.
        """
        raise ValueError("Person boxes belong to an image; 3D poses link to their 2D source by track id instead.")

    def mirror_boxes(self, boxes: FloatArray) -> FloatArray:
        """
        Reject boxes, as :meth:`validate_boxes` does.

        Parameters
        ----------
        boxes : FloatArray
            Boxes of shape (N, 4).

        Returns
        -------
        FloatArray
            Never returns.

        Raises
        ------
        ValueError
            Always.
        """
        self.validate_boxes(boxes)
        return boxes

    def to_points(self, coordinates: FloatArray) -> Points3D:
        """
        Wrap coordinates as Geometry 3D points.

        Parameters
        ----------
        coordinates : FloatArray
            Array of shape (M, 3).

        Returns
        -------
        Points3D
            Points in this space's unit.
        """
        return Points3D(value=coordinates)
