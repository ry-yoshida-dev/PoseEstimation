import numpy as np
import pytest
from cartesian_axis import SoftwareCoordinateSystem
from geometry.planar import Points2D
from geometry.spatial import Points3D
from units import LengthUnit, MetricPrefix

from pose_estimation import (
    COCO_17,
    HUMAN36M_17,
    ImageCoordinateSpace,
    PixelOrigin,
    SpatialCoordinateSpace,
    SpatialReference,
)


@pytest.mark.parametrize(("origin", "expected"), [(PixelOrigin.PIXEL_CENTER, 89.0), (PixelOrigin.PIXEL_CORNER, 90.0)])
def test_image_mirror_depends_on_pixel_origin(origin: PixelOrigin, expected: float) -> None:
    space = ImageCoordinateSpace(width=100, height=50, pixel_origin=origin)
    mirrored = space.mirror(np.array([[10.0, 5.0]]))
    np.testing.assert_allclose(mirrored, [[expected, 5.0]])
    boxes = space.mirror_boxes(np.array([[10.0, 0.0, 30.0, 20.0]]))
    np.testing.assert_allclose(boxes, [[expected - 20.0, 0.0, expected, 20.0]])
    assert space.dimension == 2
    assert isinstance(space.to_points(np.zeros((3, 2))), Points2D)


@pytest.mark.parametrize(("width", "height"), [(0, 10), (10, -1), (float("inf"), 10)])
def test_image_space_rejects_bad_size(width: float, height: float) -> None:
    with pytest.raises(ValueError, match="positive and finite"):
        ImageCoordinateSpace(width=width, height=height)


def test_spatial_mirror_negates_the_right_axis() -> None:
    coordinates = np.array([[1.0, 2.0, 3.0]])
    opencv = SpatialCoordinateSpace()
    np.testing.assert_allclose(opencv.mirror(coordinates), [[-1.0, 2.0, 3.0]])
    unreal = SpatialCoordinateSpace(
        reference=SpatialReference.WORLD, coordinate_system=SoftwareCoordinateSystem.UNREAL_ENGINE.coordinate_system
    )
    np.testing.assert_allclose(unreal.mirror(coordinates), [[1.0, -2.0, 3.0]])
    assert opencv.dimension == 3
    assert isinstance(opencv.to_points(np.zeros((2, 3))), Points3D)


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
        SpatialCoordinateSpace(root_name="root")


def test_spatial_space_checks_root_and_rejects_boxes() -> None:
    space = SpatialCoordinateSpace(reference=SpatialReference.ROOT_RELATIVE, root_name="root")
    space.validate_layout(HUMAN36M_17)
    with pytest.raises(ValueError, match="not in layout"):
        space.validate_layout(COCO_17)
    with pytest.raises(ValueError, match="belong to an image"):
        space.validate_boxes(np.zeros((1, 4)))
    with pytest.raises(ValueError, match="belong to an image"):
        space.mirror_boxes(np.zeros((1, 4)))


def test_pixel_origin_edge_offset_agrees_with_the_mirror() -> None:
    for origin in PixelOrigin:
        assert origin.mirror_sum(10.0) + 2.0 * origin.edge_offset == pytest.approx(10.0)
