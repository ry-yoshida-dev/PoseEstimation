from typing import cast

import numpy as np
import pytest
from array_type import BoolArray, FloatArray, IntegerArray
from geometry.planar import Box2DFormat, Boxes2D, Points2D
from geometry.spatial import Points3D

from pose_estimation import (
    COCO_17,
    HUMAN36M_17,
    BodyPart,
    CocoKeypoint,
    ImageCoordinateSpace,
    PoseResult,
    SpatialCoordinateSpace,
)

IMAGE = ImageCoordinateSpace(width=200, height=100)


def xyxy(values: FloatArray) -> Boxes2D[FloatArray]:
    return Boxes2D(values, Box2DFormat.XYXY)


def random_coordinates(count: int, size: int = 17, dimension: int = 2, seed: int = 0) -> FloatArray:
    return np.random.default_rng(seed).uniform(0.0, 90.0, (count, size, dimension))


def image_poses(count: int = 2) -> PoseResult[ImageCoordinateSpace]:
    return PoseResult.create(
        COCO_17,
        IMAGE,
        random_coordinates(count),
        scores=np.random.default_rng(1).uniform(0.1, 1.0, (count, 17)),
        person_scores=np.linspace(0.5, 0.9, count),
        boxes=xyxy(np.tile([10.0, 20.0, 60.0, 90.0], (count, 1))),
        track_ids=np.arange(count, dtype=np.int64) + 7,
    )


def test_create_fills_defaults_from_finite_coordinates() -> None:
    coordinates = random_coordinates(2)
    coordinates[0, 3] = np.nan
    poses = PoseResult.create(COCO_17, IMAGE, coordinates)
    assert len(poses) == poses.person_count == 2
    assert poses.dimension == 2
    assert not poses.is_valid[0, 3]
    assert poses.is_valid.sum() == 33
    np.testing.assert_array_equal(poses.scores, poses.is_valid.astype(np.float64))
    assert "persons=2" in repr(poses)


def test_arrays_are_read_only() -> None:
    poses = image_poses()
    assert poses.boxes is not None
    for values in (poses.coordinates, poses.scores, poses.is_valid, poses.boxes.value, poses.track_ids):
        assert values is not None
        assert not values.flags.writeable


def test_empty_result() -> None:
    poses = PoseResult.empty(COCO_17, IMAGE)
    assert len(poses) == 0
    assert poses.coordinates.shape == (0, 17, 2)


def test_boxes_keep_their_format() -> None:
    boxes = Boxes2D(np.array([[10.0, 20.0, 50.0, 70.0]]), Box2DFormat.XYWH)
    poses = PoseResult.create(COCO_17, IMAGE, random_coordinates(1), boxes=boxes)
    assert poses.boxes is not None
    assert poses.boxes.box_format is Box2DFormat.XYWH
    np.testing.assert_allclose(poses.boxes.to_format(Box2DFormat.XYXY), [[10.0, 20.0, 60.0, 90.0]])
    assert PoseResult.create(COCO_17, IMAGE, random_coordinates(1)).boxes is None


def valid_mask(count: int) -> BoolArray:
    return np.ones((count, 17), dtype=np.bool_)


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"coordinates": np.zeros((1, 16, 2))}, ValueError, "shape"),
        ({"coordinates": np.zeros((1, 17, 3))}, ValueError, "need 2 values"),
        ({"coordinates": np.zeros((1, 17, 2), dtype=np.int64)}, TypeError, "floating"),
        ({"scores": np.zeros((1, 17), dtype=np.int64)}, TypeError, "floating"),
        ({"scores": np.zeros((2, 17))}, ValueError, "scores must have shape"),
        ({"is_valid": np.ones((1, 17), dtype=np.int64)}, TypeError, "boolean"),
        ({"coordinates": np.full((1, 17, 2), np.nan)}, ValueError, "finite coordinates"),
        ({"scores": np.full((1, 17), np.inf)}, ValueError, "finite scores"),
        ({"person_scores": np.array([np.inf])}, ValueError, "Person scores must be finite"),
        ({"person_scores": np.zeros(2)}, ValueError, "Person scores must have shape"),
        ({"person_scores": np.zeros(1, dtype=np.int64)}, TypeError, "Person scores"),
        ({"boxes": xyxy(np.zeros((2, 4)))}, ValueError, "Boxes must have shape"),
        ({"boxes": xyxy(cast(FloatArray, np.zeros((1, 4), dtype=np.int64)))}, TypeError, "Boxes"),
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
    } | changes
    with pytest.raises(error, match=message):
        PoseResult(**arguments)  # type: ignore[arg-type, type-var]


def test_repeated_track_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="unique"):
        PoseResult.create(COCO_17, IMAGE, random_coordinates(2), track_ids=np.array([3, 3]))


def test_unknown_values_and_empty_boxes_are_kept() -> None:
    poses = PoseResult.create(
        COCO_17,
        IMAGE,
        random_coordinates(2),
        person_scores=np.array([0.5, np.nan]),
        boxes=xyxy(np.array([[5.0, 0.0, 1.0, 1.0], [np.nan] * 4])),
    )
    assert poses.boxes is not None


def test_spatial_batches_reject_boxes_and_check_rank() -> None:
    with pytest.raises(ValueError, match="belong to an image"):
        PoseResult.create(HUMAN36M_17, SpatialCoordinateSpace(), np.zeros((1, 17, 3)), boxes=xyxy(np.zeros((1, 4))))
    with pytest.raises(ValueError, match=r"\(N, K, D\)"):
        PoseResult.create(COCO_17, IMAGE, np.zeros((17, 2)))


def test_select_keypoints_returns_part_sub_arrays() -> None:
    poses = image_poses()
    selected = poses.select_keypoints(BodyPart.RIGHT_ARM)
    assert selected.keypoints == (CocoKeypoint.RIGHT_SHOULDER, CocoKeypoint.RIGHT_ELBOW, CocoKeypoint.RIGHT_WRIST)
    np.testing.assert_array_equal(selected.indices, [6, 8, 10])
    np.testing.assert_array_equal(selected.coordinates, poses.coordinates[:, [6, 8, 10]])
    np.testing.assert_array_equal(selected.scores, poses.scores[:, [6, 8, 10]])
    assert selected.is_valid.shape == (2, 3)
    assert not selected.coordinates.flags.writeable
    single = poses.select_keypoints(CocoKeypoint.NOSE)
    assert single.coordinates.shape == (2, 1, 2)


def test_select_keeps_persons_by_index_or_mask() -> None:
    poses = image_poses(3)
    taken = poses.select(np.array([2, 0]))
    np.testing.assert_array_equal(taken.coordinates, poses.coordinates[[2, 0]])
    assert taken.track_ids is not None
    assert taken.track_ids.tolist() == [9, 7]
    masked = poses.select(np.array([False, True, False]))
    assert len(masked) == 1
    assert masked.person_scores is not None
    with pytest.raises(IndexError):
        poses.select(np.array([True, False]))
    for outside in ([-1], [3]):
        with pytest.raises(IndexError):
            poses.select(np.array(outside))
        with pytest.raises(IndexError):
            poses.select(cast(IntegerArray, outside))
    for rows in ([2, 0], [False, True, False], []):
        listed = poses.select(cast(IntegerArray, rows))
        np.testing.assert_array_equal(listed.coordinates, poses.coordinates[rows])


def test_keypoint_bounds_use_valid_keypoints_only() -> None:
    coordinates = np.zeros((2, 17, 2))
    coordinates[0, :, 0] = np.arange(17)
    coordinates[0, :, 1] = 5.0
    coordinates[0, 16] = [1000.0, 1000.0]
    is_valid = np.ones((2, 17), dtype=np.bool_)
    is_valid[0, 16] = False
    is_valid[1] = False
    poses = PoseResult.create(COCO_17, IMAGE, coordinates, is_valid=is_valid)
    minimum, maximum = poses.keypoint_bounds()
    np.testing.assert_allclose(minimum[0], [0.0, 5.0])
    np.testing.assert_allclose(maximum[0], [15.0, 5.0])
    assert np.all(np.isnan(minimum[1])) and np.all(np.isnan(maximum[1]))


def test_points_are_typed_by_space() -> None:
    poses = image_poses()
    points: Points2D = poses.points(0)
    assert points.value.shape == (17, 2)
    spatial = PoseResult.create(HUMAN36M_17, SpatialCoordinateSpace(), random_coordinates(1, dimension=3))
    spatial_points: Points3D = spatial.points(0, is_valid_only=False)
    assert spatial_points.value.shape == (17, 3)
    with pytest.raises(IndexError):
        poses.points(2)


def test_points_drop_invalid_keypoints() -> None:
    coordinates = random_coordinates(1)
    coordinates[0, :5] = np.nan
    poses = PoseResult.create(COCO_17, IMAGE, coordinates)
    assert poses.points(0).value.shape == (12, 2)
    assert poses.points(0, is_valid_only=False).value.shape == (17, 2)


def test_normalized_scores_are_limited_and_keep_the_raw_scores() -> None:
    scores = np.full((1, COCO_17.size), 0.5)
    scores[0, :4] = (-0.2, 0.0, 1.0, 1.06)
    poses = PoseResult.create(
        COCO_17, ImageCoordinateSpace(width=10, height=10), np.zeros((1, COCO_17.size, 2)), scores=scores
    )
    np.testing.assert_array_equal(poses.normalized_scores[0, :5], [0.0, 0.0, 1.0, 1.0, 0.5])
    np.testing.assert_array_equal(poses.scores, scores)
    assert not poses.normalized_scores.flags.writeable
