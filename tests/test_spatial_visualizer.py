from dataclasses import replace

import numpy as np
import pytest
from array_type import BoolArray, FloatArray
from cartesian_axis import SoftwareCoordinateSystem
from color.container import Hex
from image_drawing import DrawerConfig, DrawingBackend
from PIL import Image

from pose_estimation import (
    COCO_17,
    CocoKeypoint,
    PoseResult,
    PoseStyle,
    SpatialCoordinateSpace,
    SpatialPoseVisualizer,
    SpatialReference,
    SpatialView,
)
from pose_estimation.visualization.spatial.floor_grid import FloorGrid
from pose_estimation.visualization.spatial.projection import ViewProjection

type SpatialPoses = PoseResult[SpatialCoordinateSpace]

_VIEW: SpatialView = SpatialView(width=240, height=200, is_floor_drawn=False)
_CAMERA: SpatialCoordinateSpace = SpatialCoordinateSpace(reference=SpatialReference.CAMERA)


def _persons(count: int = 1) -> FloatArray:
    return np.random.default_rng(0).uniform(-0.8, 0.8, (count, COCO_17.size, 3)) + np.asarray([0.0, 0.0, 4.0])


def _pixels(poses: SpatialPoses, view: SpatialView = _VIEW, style: PoseStyle | None = None) -> np.ndarray:
    image: Image.Image = SpatialPoseVisualizer(view=view, style=PoseStyle() if style is None else style).draw(poses)
    assert image.size == (view.width, view.height)
    return np.asarray(image)


def _is_drawn(pixels: np.ndarray, view: SpatialView = _VIEW) -> BoolArray:
    color: Hex = view.background_color
    is_drawn: BoolArray = (pixels != np.asarray([color.r, color.g, color.b])).any(axis=2)
    return is_drawn


@pytest.mark.parametrize(
    ("azimuth", "elevation", "point", "direction"),
    [
        (0.0, 0.0, (1.0, 0.0, 0.0), (1.0, 0.0)),
        (0.0, 0.0, (0.0, 1.0, 0.0), (0.0, 1.0)),
        # From the right of the camera, what is farther from the camera lies to the right.
        (90.0, 0.0, (0.0, 0.0, 1.0), (1.0, 0.0)),
        (180.0, 0.0, (1.0, 0.0, 0.0), (-1.0, 0.0)),
        # From above, what is farther from the camera lies higher.
        (0.0, 90.0, (0.0, 0.0, 1.0), (0.0, -1.0)),
        (0.0, -90.0, (0.0, 0.0, 1.0), (0.0, 1.0)),
    ],
)
def test_angles_move_the_viewer_around_the_scene(
    azimuth: float, elevation: float, point: tuple[float, float, float], direction: tuple[float, float]
) -> None:
    view: SpatialView = SpatialView(azimuth_degrees=azimuth, elevation_degrees=elevation, width=201, height=101)
    projection: ViewProjection = ViewProjection(view, np.asarray([5.0, 6.0, 7.0]), 1.0)
    pixels, depths = projection.project(np.asarray([point, (0.0, 0.0, 0.0)]) + projection.center)
    np.testing.assert_allclose(pixels[1], [100.0, 50.0], atol=1e-9)
    offset: FloatArray = pixels[0] - pixels[1]
    np.testing.assert_allclose(offset / np.linalg.norm(offset), direction, atol=1e-9)
    np.testing.assert_allclose(depths[0], depths[1])


@pytest.mark.parametrize("field_of_view", [5.0, 30.0, 100.0])
def test_the_scene_fits_from_every_side(field_of_view: float) -> None:
    points: FloatArray = np.random.default_rng(1).normal(size=(500, 3)) * [3.0, 1.0, 2.0]
    for azimuth in range(0, 360, 30):
        view: SpatialView = replace(_VIEW, azimuth_degrees=float(azimuth), field_of_view_degrees=field_of_view)
        pixels, depths = ViewProjection.around(view, points).project(points)
        assert (depths > 0.0).all()
        assert (pixels >= 0.0).all() and (pixels <= [view.width - 1, view.height - 1]).all()


def _expressed(points: FloatArray, software: SoftwareCoordinateSystem) -> FloatArray:
    """
    Points given as right, down and forward in the axes of a program.
    """
    right, down, forward = np.moveaxis(points, -1, 0)
    match software:
        case SoftwareCoordinateSystem.OPENCV:
            axes = (right, down, forward)
        case SoftwareCoordinateSystem.UNITY:
            axes = (right, -down, forward)
        case SoftwareCoordinateSystem.BLENDER | SoftwareCoordinateSystem.AUTOCAD:
            axes = (right, forward, -down)
        case SoftwareCoordinateSystem.UNREAL_ENGINE:
            axes = (forward, right, -down)
        case SoftwareCoordinateSystem.PLOTLY:
            axes = (forward, -right, -down)
    return np.stack(axes, axis=-1)


@pytest.mark.parametrize("software", list(SoftwareCoordinateSystem))
def test_every_coordinate_system_shows_the_same_scene(software: SoftwareCoordinateSystem) -> None:
    points: FloatArray = _persons(2)
    expected: np.ndarray = _pixels(PoseResult.create(COCO_17, _CAMERA, points))
    space: SpatialCoordinateSpace = replace(_CAMERA, coordinate_system=software.coordinate_system)
    np.testing.assert_array_equal(_pixels(PoseResult.create(COCO_17, space, _expressed(points, software))), expected)


def test_the_unit_does_not_change_the_image() -> None:
    points: FloatArray = _persons()
    np.testing.assert_array_equal(
        _pixels(PoseResult.create(COCO_17, _CAMERA, points)),
        _pixels(PoseResult.create(COCO_17, _CAMERA, 1024.0 * points)),
    )


@pytest.mark.parametrize("azimuth", [0.0, 180.0])
def test_the_nearer_limb_covers_the_farther_one(azimuth: float) -> None:
    # The forearms cross in front of the camera, the left one a little closer to it.
    points: FloatArray = np.zeros((1, COCO_17.size, 3))
    is_valid: BoolArray = np.zeros((1, COCO_17.size), dtype=np.bool_)
    ends: dict[CocoKeypoint, tuple[float, float, float]] = {
        CocoKeypoint.LEFT_ELBOW: (-1.0, -1.0, 3.9),
        CocoKeypoint.LEFT_WRIST: (1.0, 1.0, 3.9),
        CocoKeypoint.RIGHT_ELBOW: (1.0, -1.0, 4.1),
        CocoKeypoint.RIGHT_WRIST: (-1.0, 1.0, 4.1),
    }
    for keypoint, position in ends.items():
        points[0, keypoint] = position
        is_valid[0, keypoint] = True
    view: SpatialView = replace(_VIEW, azimuth_degrees=azimuth, elevation_degrees=0.0, width=201, height=201)
    crossing: PoseResult[SpatialCoordinateSpace] = PoseResult.create(COCO_17, _CAMERA, points, is_valid=is_valid)
    nearer: tuple[CocoKeypoint, CocoKeypoint] = (
        (CocoKeypoint.LEFT_ELBOW, CocoKeypoint.LEFT_WRIST)
        if azimuth == 0.0
        else (CocoKeypoint.RIGHT_ELBOW, CocoKeypoint.RIGHT_WRIST)
    )
    is_shown: BoolArray = np.zeros_like(is_valid)
    is_shown[0, list(nearer)] = True
    alone: PoseResult[SpatialCoordinateSpace] = PoseResult.create(COCO_17, _CAMERA, points, is_valid=is_shown)
    np.testing.assert_array_equal(_pixels(crossing, view)[100, 100], _pixels(alone, view)[100, 100])


def test_poses_around_their_roots_stand_side_by_side() -> None:
    persons: FloatArray = np.repeat(_persons(), 3, axis=0)
    view: SpatialView = replace(_VIEW, azimuth_degrees=0.0, elevation_degrees=0.0, width=600)
    space: SpatialCoordinateSpace = SpatialCoordinateSpace(reference=SpatialReference.ROOT_RELATIVE)
    columns: BoolArray = _is_drawn(_pixels(PoseResult.create(COCO_17, space, persons), view), view).any(axis=0)
    # Two gaps between three persons.
    assert np.count_nonzero(np.diff(columns.astype(np.int64)) == 1) == 3
    together: BoolArray = _is_drawn(_pixels(PoseResult.create(COCO_17, _CAMERA, persons), view), view).any(axis=0)
    assert np.count_nonzero(np.diff(together.astype(np.int64)) == 1) == 1


def test_scenes_without_a_keypoint_show_the_background() -> None:
    nobody: SpatialPoses = PoseResult.create(COCO_17, _CAMERA, np.empty((0, COCO_17.size, 3)))
    unlocated: SpatialPoses = PoseResult.create(COCO_17, _CAMERA, np.full((2, COCO_17.size, 3), np.nan))
    for poses in (nobody, unlocated):
        assert not _is_drawn(_pixels(poses)).any()


def test_a_person_without_keypoints_does_not_disturb_the_others() -> None:
    points: FloatArray = _persons(2)
    points[1] = np.nan
    both: SpatialPoses = PoseResult.create(COCO_17, _CAMERA, points)
    np.testing.assert_array_equal(_pixels(both), _pixels(both.select(np.asarray([0], dtype=np.int64))))


@pytest.mark.parametrize("backend", list(DrawingBackend))
def test_the_floor_lies_under_the_lowest_keypoint(backend: DrawingBackend) -> None:
    poses: SpatialPoses = PoseResult.create(COCO_17, _CAMERA, _persons())
    visualizer: SpatialPoseVisualizer = SpatialPoseVisualizer(
        view=replace(_VIEW, is_floor_drawn=True), drawer=DrawerConfig(backend=backend)
    )
    without: SpatialPoseVisualizer = replace(visualizer, view=_VIEW)
    assert _is_drawn(np.asarray(visualizer.draw(poses))).sum() > _is_drawn(np.asarray(without.draw(poses))).sum()


@pytest.mark.parametrize(("radius", "cell"), [(0.95, 0.2), (1.2, 0.5), (9.0, 2.0), (950.0, 200.0)])
def test_floor_cells_have_round_sizes_and_fixed_places(radius: float, cell: float) -> None:
    for center in ((0.0, 0.0, 0.0), (0.37 * radius, 0.0, 4.1 * radius)):
        grid: FloorGrid = FloorGrid.under(np.asarray(center), radius, 1.5)
        assert (grid.starts[:, 1] == 1.5).all() and (grid.ends[:, 1] == 1.5).all()
        is_along_forward: BoolArray = grid.starts[:, 0] == grid.ends[:, 0]
        positions: FloatArray = grid.starts[is_along_forward, 0]
        np.testing.assert_allclose(np.diff(positions), cell)
        np.testing.assert_allclose(positions / cell, np.round(positions / cell), atol=1e-9)
        distances: FloatArray = np.hypot(grid.ends[:, 0] - center[0], grid.ends[:, 2] - center[2])
        np.testing.assert_allclose(distances, FloorGrid.EXTENT * radius)


def test_labels_belong_to_their_persons() -> None:
    points: FloatArray = _persons(2)
    points[1] += [0.0, 0.0, 5.0]
    poses: SpatialPoses = PoseResult.create(COCO_17, _CAMERA, points)
    visualizer: SpatialPoseVisualizer = SpatialPoseVisualizer(view=_VIEW)
    first, second = (np.asarray(visualizer.draw(poses, labels=labels)) for labels in (["near", ""], ["", "near"]))
    assert not np.array_equal(first, second)
    with pytest.raises(ValueError, match="one text per person"):
        visualizer.draw(poses, labels=["near"])


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("azimuth_degrees", float("nan")),
        ("elevation_degrees", 91.0),
        ("field_of_view_degrees", 180.0),
        ("width", 0),
    ],
)
def test_impossible_views_are_refused(name: str, value: float) -> None:
    with pytest.raises(ValueError):
        SpatialView(**{name: value})  # type: ignore[arg-type]
