import numpy as np
import pytest
from array_type import BoolArray, FloatArray
from geometry.planar import Box2DFormat, Boxes2D, Points2D
from geometry.spatial import Points3D

from pose_estimation import (
    COCO_17,
    HUMAN36M_17,
    BodyPart,
    CocoKeypoint,
    ImageCoordinateSpace,
    PoseBatch,
    SpatialCoordinateSpace,
)

IMAGE = ImageCoordinateSpace(width=200, height=100)


def random_coordinates(count: int, size: int = 17, dimension: int = 2, seed: int = 0) -> FloatArray:
    return np.random.default_rng(seed).uniform(0.0, 90.0, (count, size, dimension))


def image_poses(count: int = 2) -> PoseBatch[ImageCoordinateSpace]:
    return PoseBatch.create(
        COCO_17,
        IMAGE,
        random_coordinates(count),
        scores=np.random.default_rng(1).uniform(0.1, 1.0, (count, 17)),
        person_scores=np.linspace(0.5, 0.9, count),
        boxes=np.tile([10.0, 20.0, 60.0, 90.0], (count, 1)),
        track_ids=np.arange(count, dtype=np.int64) + 7,
    )


def test_create_fills_defaults_from_finite_coordinates() -> None:
    coordinates = random_coordinates(2)
    coordinates[0, 3] = np.nan
    poses = PoseBatch.create(COCO_17, IMAGE, coordinates)
    assert len(poses) == poses.person_count == 2
    assert poses.dimension == 2
    assert not poses.is_valid[0, 3]
    assert poses.is_valid.sum() == 33
    np.testing.assert_array_equal(poses.is_visible, poses.is_valid)
    np.testing.assert_array_equal(poses.scores, poses.is_valid.astype(np.float64))
    assert "persons=2" in repr(poses)


def test_arrays_are_read_only() -> None:
    poses = image_poses()
    for values in (poses.coordinates, poses.scores, poses.is_valid, poses.boxes, poses.track_ids):
        assert values is not None
        assert not values.flags.writeable


def test_empty_batch() -> None:
    poses = PoseBatch.empty(COCO_17, IMAGE)
    assert len(poses) == 0
    assert poses.flip_horizontal().coordinates.shape == (0, 17, 2)


def test_create_accepts_geometry_boxes() -> None:
    boxes = Boxes2D.register(np.array([[10.0, 20.0, 50.0, 70.0]]), Box2DFormat.XYWH)
    poses = PoseBatch.create(COCO_17, IMAGE, random_coordinates(1), boxes=boxes)
    assert poses.boxes is not None
    np.testing.assert_allclose(poses.boxes, [[10.0, 20.0, 60.0, 90.0]])
    geometry = poses.geometry_boxes()
    assert geometry is not None
    np.testing.assert_allclose(geometry.value, poses.boxes)
    assert PoseBatch.create(COCO_17, IMAGE, random_coordinates(1)).geometry_boxes() is None


def valid_mask(count: int) -> BoolArray:
    return np.ones((count, 17), dtype=np.bool_)


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"coordinates": np.zeros((1, 16, 2))}, ValueError, "shape"),
        ({"coordinates": np.zeros((1, 17, 3))}, ValueError, "shape"),
        ({"coordinates": np.zeros((1, 17, 2), dtype=np.int64)}, TypeError, "floating"),
        ({"scores": np.zeros((1, 17), dtype=np.int64)}, TypeError, "floating"),
        ({"scores": np.zeros((2, 17))}, ValueError, "scores must have shape"),
        ({"is_valid": np.ones((1, 17), dtype=np.int64)}, TypeError, "boolean"),
        ({"is_visible": np.ones((1, 17), dtype=np.bool_), "is_valid": np.zeros((1, 17), dtype=np.bool_)}, ValueError,
         "also be valid"),
        ({"coordinates": np.full((1, 17, 2), np.nan)}, ValueError, "finite coordinates"),
        ({"scores": np.full((1, 17), np.inf)}, ValueError, "finite scores"),
        ({"person_scores": np.array([np.inf])}, ValueError, "Person scores must be finite"),
        ({"person_scores": np.zeros(2)}, ValueError, "Person scores must have shape"),
        ({"person_scores": np.zeros(1, dtype=np.int64)}, TypeError, "Person scores"),
        ({"boxes": np.zeros((1, 3))}, ValueError, "Boxes must have shape"),
        ({"boxes": np.array([[5.0, 0.0, 1.0, 1.0]])}, ValueError, "x1 <= x2"),
        ({"boxes": np.array([[np.nan, 0.0, 1.0, 1.0]])}, ValueError, "all NaN"),
        ({"boxes": np.zeros((1, 4), dtype=np.int64)}, TypeError, "Boxes"),
        ({"track_ids": np.zeros(1)}, TypeError, "integers"),
        ({"track_ids": np.zeros(2, dtype=np.int64)}, ValueError, "Track ids must have shape"),
    ],
)  # fmt: skip
def test_invalid_batches_are_rejected(changes: dict[str, object], error: type[Exception], message: str) -> None:
    arguments: dict[str, object] = {
        "layout": COCO_17,
        "space": IMAGE,
        "coordinates": np.zeros((1, 17, 2)),
        "scores": np.ones((1, 17)),
        "is_valid": valid_mask(1),
        "is_visible": valid_mask(1),
    } | changes
    with pytest.raises(error, match=message):
        PoseBatch(**arguments)  # type: ignore[arg-type, type-var]


def test_repeated_track_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="unique"):
        PoseBatch.create(COCO_17, IMAGE, random_coordinates(2), track_ids=np.array([3, 3]))


def test_unknown_boxes_and_person_scores_may_be_nan() -> None:
    poses = PoseBatch.create(
        COCO_17,
        IMAGE,
        random_coordinates(2),
        person_scores=np.array([0.5, np.nan]),
        boxes=np.array([[0.0, 0.0, 1.0, 1.0], [np.nan] * 4]),
    )
    assert poses.boxes is not None


def test_spatial_batches_reject_boxes_and_check_rank() -> None:
    with pytest.raises(ValueError, match="belong to an image"):
        PoseBatch.create(HUMAN36M_17, SpatialCoordinateSpace(), np.zeros((1, 17, 3)), boxes=np.zeros((1, 4)))
    with pytest.raises(ValueError, match=r"\(N, K, D\)"):
        PoseBatch.create(COCO_17, IMAGE, np.zeros((17, 2)))


def test_select_returns_part_sub_arrays() -> None:
    poses = image_poses()
    selection = poses.select(BodyPart.RIGHT_ARM)
    assert selection.keypoints == (CocoKeypoint.RIGHT_SHOULDER, CocoKeypoint.RIGHT_ELBOW, CocoKeypoint.RIGHT_WRIST)
    np.testing.assert_array_equal(selection.indices, [6, 8, 10])
    np.testing.assert_array_equal(selection.coordinates, poses.coordinates[:, [6, 8, 10]])
    np.testing.assert_array_equal(selection.scores, poses.scores[:, [6, 8, 10]])
    assert selection.is_valid.shape == selection.is_visible.shape == (2, 3)
    assert not selection.coordinates.flags.writeable
    single = poses.select("nose")
    assert single.coordinates.shape == (2, 1, 2)


def test_take_selects_persons_by_index_or_mask() -> None:
    poses = image_poses(3)
    taken = poses.take([2, 0])
    np.testing.assert_array_equal(taken.coordinates, poses.coordinates[[2, 0]])
    assert taken.track_ids is not None
    assert taken.track_ids.tolist() == [9, 7]
    masked = poses.take(np.array([False, True, False]))
    assert len(masked) == 1
    assert masked.person_scores is not None
    with pytest.raises(ValueError, match="mask"):
        poses.take(np.array([True, False]))


def test_flip_mirrors_and_swaps_left_and_right() -> None:
    poses = image_poses()
    flipped = poses.flip_horizontal()
    left_wrist, right_wrist = CocoKeypoint.LEFT_WRIST, CocoKeypoint.RIGHT_WRIST
    np.testing.assert_allclose(flipped.coordinates[:, right_wrist, 0], 199.0 - poses.coordinates[:, left_wrist, 0])
    np.testing.assert_allclose(flipped.coordinates[:, right_wrist, 1], poses.coordinates[:, left_wrist, 1])
    np.testing.assert_array_equal(flipped.scores[:, right_wrist], poses.scores[:, left_wrist])
    np.testing.assert_allclose(flipped.coordinates[:, 0, 0], 199.0 - poses.coordinates[:, 0, 0])
    assert flipped.boxes is not None
    np.testing.assert_allclose(flipped.boxes[0], [139.0, 20.0, 189.0, 90.0])
    twice = flipped.flip_horizontal()
    np.testing.assert_allclose(twice.coordinates, poses.coordinates)
    assert twice.boxes is not None and poses.boxes is not None
    np.testing.assert_allclose(twice.boxes, poses.boxes)


def test_flip_3d_negates_right_axis_and_swaps() -> None:
    coordinates = random_coordinates(1, dimension=3)
    poses = PoseBatch.create(HUMAN36M_17, SpatialCoordinateSpace(), coordinates)
    flipped = poses.flip_horizontal()
    np.testing.assert_allclose(flipped.coordinates[0, 1], coordinates[0, 4] * [-1.0, 1.0, 1.0])
    np.testing.assert_allclose(flipped.coordinates[0, 0], coordinates[0, 0] * [-1.0, 1.0, 1.0])


def test_keypoint_bounds_use_valid_keypoints_only() -> None:
    coordinates = np.zeros((2, 17, 2))
    coordinates[0, :, 0] = np.arange(17)
    coordinates[0, :, 1] = 5.0
    coordinates[0, 16] = [1000.0, 1000.0]
    is_valid = np.ones((2, 17), dtype=np.bool_)
    is_valid[0, 16] = False
    is_valid[1] = False
    poses = PoseBatch.create(COCO_17, IMAGE, coordinates, is_valid=is_valid)
    minimum, maximum = poses.keypoint_bounds()
    np.testing.assert_allclose(minimum[0], [0.0, 5.0])
    np.testing.assert_allclose(maximum[0], [15.0, 5.0])
    assert np.all(np.isnan(minimum[1])) and np.all(np.isnan(maximum[1]))


def test_points_are_typed_by_space() -> None:
    poses = image_poses()
    points: Points2D = poses.points(0)
    assert points.value.shape == (17, 2)
    spatial = PoseBatch.create(HUMAN36M_17, SpatialCoordinateSpace(), random_coordinates(1, dimension=3))
    spatial_points: Points3D = spatial.points(0, is_valid_only=False)
    assert spatial_points.value.shape == (17, 3)
    with pytest.raises(IndexError):
        poses.points(2)


def test_points_drop_invalid_keypoints() -> None:
    coordinates = random_coordinates(1)
    coordinates[0, :5] = np.nan
    poses = PoseBatch.create(COCO_17, IMAGE, coordinates)
    assert poses.points(0).value.shape == (12, 2)
    assert poses.points(0, is_valid_only=False).value.shape == (17, 2)
