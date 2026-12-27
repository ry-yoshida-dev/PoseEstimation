import numpy as np
import pytest
from cartesian_axis import SoftwareCoordinateSystem
from geometry.planar import Box2DFormat, Boxes2D, Points2D
from geometry.spatial import Points3D
from units import LengthUnit, MetricPrefix

from pose_estimation import (
    COCO_17,
    HUMAN36M_17,
    Human36mKeypoint,
    ImageCoordinateSpace,
    PixelOrigin,
    SpatialCoordinateSpace,
    SpatialReference,
)


def test_spaces_fix_the_dimension_and_the_point_type() -> None:
    image = ImageCoordinateSpace(width=100, height=50)
    assert image.dimension == 2
    assert isinstance(image.to_points(np.zeros((3, 2))), Points2D)
    spatial = SpatialCoordinateSpace(
        reference=SpatialReference.WORLD, coordinate_system=SoftwareCoordinateSystem.UNREAL_ENGINE.coordinate_system
    )
    assert spatial.dimension == 3
    assert isinstance(spatial.to_points(np.zeros((2, 3))), Points3D)


@pytest.mark.parametrize(("width", "height"), [(0, 10), (10, -1), (float("inf"), 10)])
def test_image_space_rejects_bad_size(width: float, height: float) -> None:
    with pytest.raises(ValueError, match="positive and finite"):
        ImageCoordinateSpace(width=width, height=height)


def test_spatial_space_defaults_and_validation() -> None:
    space = SpatialCoordinateSpace()
    assert space.reference is SpatialReference.CAMERA
    assert space.coordinate_system == SoftwareCoordinateSystem.OPENCV.coordinate_system
    assert space.length_unit is LengthUnit.M
    SpatialCoordinateSpace(length_prefix=MetricPrefix.MILLI)
    SpatialCoordinateSpace(length_unit=None)
    with pytest.raises(ValueError, match="Only the meter"):
        SpatialCoordinateSpace(length_unit=LengthUnit.INCH, length_prefix=MetricPrefix.MILLI)
    with pytest.raises(ValueError, match="root-relative"):
        SpatialCoordinateSpace(root=Human36mKeypoint.ROOT)


def test_spatial_space_checks_root_and_rejects_boxes() -> None:
    space = SpatialCoordinateSpace(reference=SpatialReference.ROOT_RELATIVE, root=Human36mKeypoint.ROOT)
    space.validate_layout(HUMAN36M_17)
    with pytest.raises(ValueError, match="not in layout"):
        space.validate_layout(COCO_17)
    with pytest.raises(ValueError, match="belong to an image"):
        space.validate_boxes(Boxes2D(np.zeros((1, 4)), Box2DFormat.XYXY))


def test_pixel_origin_measures_from_the_image_edge() -> None:
    assert PixelOrigin.PIXEL_CENTER.edge_offset == 0.5
    assert PixelOrigin.PIXEL_CORNER.edge_offset == 0.0


def test_image_spaces_are_made_from_sizes() -> None:
    spaces = ImageCoordinateSpace.of_sizes(np.asarray([(640, 480), (100, 50), (640, 480)], dtype=np.int64))
    assert [(space.width, space.height) for space in spaces] == [(640, 480), (100, 50), (640, 480)]
