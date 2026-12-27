from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

from array_type import FloatArray
from cartesian_axis import CartesianCoordinateSystem, SoftwareCoordinateSystem
from geometry.planar import Boxes2D
from geometry.spatial import Points3D
from units import LengthUnit, MetricPrefix

from ...keypoints import KeypointLayout
from ..space import CoordinateSpace
from ..spatial_reference import SpatialReference


def _opencv_camera_system() -> CartesianCoordinateSystem:
    return SoftwareCoordinateSystem.OPENCV.coordinate_system


@dataclass(frozen=True)
class SpatialCoordinateSpace(CoordinateSpace[Points3D]):
    """
    Says that pose coordinates are 3D, with their origin, axes and unit, as the lifter returns them.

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
    root : IntEnum | None
        Root keypoint of a root-relative space, a member of the layout's enum, if known.

    Raises
    ------
    ValueError
        If a prefix is given without the meter, or a root keypoint without a root-relative reference.
    """

    reference: SpatialReference = SpatialReference.CAMERA
    coordinate_system: CartesianCoordinateSystem = field(default_factory=_opencv_camera_system)
    length_unit: LengthUnit | None = LengthUnit.M
    length_prefix: MetricPrefix = MetricPrefix.NONE
    root: IntEnum | None = None

    def __post_init__(self) -> None:
        if self.length_prefix is not MetricPrefix.NONE and self.length_unit is not LengthUnit.M:
            raise ValueError(f"Only the meter takes a prefix, got {self.length_prefix} with {self.length_unit}.")
        if self.root is not None and self.reference is not SpatialReference.ROOT_RELATIVE:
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
            If ``root`` is not a keypoint of the layout.
        """
        if self.root is None:
            return
        # Members of different keypoint enums compare equal by index, so the enum itself must match too.
        if not isinstance(self.root, layout.keypoint_type) or self.root not in layout.keypoints:
            raise ValueError(f"Root keypoint {self.root!r} is not in layout {layout.name!r}.")

    def validate_boxes(self, boxes: Boxes2D[FloatArray]) -> None:
        """
        Reject boxes: they are image-plane quantities, and a 3D space has no image plane.

        Parameters
        ----------
        boxes : Boxes2D[FloatArray]
            Boxes of shape (N, 4) in any format.

        Raises
        ------
        ValueError
            Always.
        """
        raise ValueError("Person boxes belong to an image; 3D poses link to their 2D source by track id instead.")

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
