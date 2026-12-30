from dataclasses import replace

import numpy as np
import pytest
from array_type import FloatArray
from array_utility import RowGroups
from geometry import Box2DFormat, Boxes2D

from pose_estimation import (
    COCO_17,
    HALPE_26,
    BodyPart,
    ImageCoordinateSpace,
    PixelOrigin,
    PoseBatch,
    PoseResult,
    SelectedKeypoints,
    SpatialCoordinateSpace,
)

type ImagePoses = PoseBatch[ImageCoordinateSpace]

_RNG: np.random.Generator = np.random.default_rng(0)
_COUNT: int = 5
_K: int = COCO_17.size
_SIZES: list[tuple[int, int]] = [(100, 80), (50, 60), (120, 90)]


def _batch(**changes: object) -> ImagePoses:
    values: dict[str, object] = {
        "layout": COCO_17,
        "coordinates": _RNG.uniform(0.0, 100.0, (_COUNT, _K, 2)),
        "scores": _RNG.uniform(0.0, 1.0, (_COUNT, _K)),
        "is_valid": np.ones((_COUNT, _K), dtype=np.bool_),
        "row_groups": RowGroups.from_counts(np.asarray([2, 0, 3], dtype=np.int64)),
        "spaces": ImageCoordinateSpace.of_sizes(np.asarray(_SIZES, dtype=np.int64)),
        "boxes": Boxes2D(_RNG.uniform(0.0, 50.0, (_COUNT, 4)), Box2DFormat.XYWH),
        "person_scores": np.linspace(0.5, 0.9, _COUNT),
        "track_ids": np.asarray([1, 2, 1, 2, 3], dtype=np.int64),
    }
    values.update(changes)
    return PoseBatch(**values)  # type: ignore[arg-type]


def _boxes(poses: PoseBatch[ImageCoordinateSpace] | PoseResult[ImageCoordinateSpace]) -> FloatArray:
    assert poses.boxes is not None
    return poses.boxes.value


def _frame(track_ids: list[int], offset: float) -> PoseResult[ImageCoordinateSpace]:
    count: int = len(track_ids)
    return PoseResult.create(
        COCO_17,
        ImageCoordinateSpace(width=64, height=48),
        np.full((count, _K, 2), offset),
        person_scores=np.full(count, offset / 10.0),
        boxes=Boxes2D(np.tile([0.0, 0.0, 10.0, 10.0], (count, 1)), Box2DFormat.XYXY),
        track_ids=np.asarray(track_ids, dtype=np.int64),
    )


def _depths(poses: PoseBatch[ImageCoordinateSpace] | PoseResult[ImageCoordinateSpace]) -> FloatArray:
    assert poses.relative_depths is not None
    return poses.relative_depths


def test_relative_depths_follow_their_persons_and_keypoints() -> None:
    depths: FloatArray = _RNG.uniform(-1.0, 1.0, (_COUNT, _K))
    poses: ImagePoses = _batch(relative_depths=depths)
    assert np.shares_memory(_depths(poses[2]), _depths(poses))
    np.testing.assert_array_equal(_depths(poses[2]), depths[2:])
    np.testing.assert_array_equal(_depths(poses[1:]), depths[2:])
    np.testing.assert_array_equal(_depths(poses.select(np.asarray([1, 4], dtype=np.int64))), depths[[1, 4]])
    np.testing.assert_array_equal(_depths(poses[2].select(np.asarray([2, 0], dtype=np.int64))), depths[[4, 2]])
    np.testing.assert_array_equal(_depths(PoseBatch.from_results([poses[0], poses[2]])), depths)
    arm: SelectedKeypoints = poses.select_keypoints(BodyPart.RIGHT_ARM)
    assert arm.relative_depths is not None
    np.testing.assert_array_equal(arm.relative_depths, depths[:, arm.indices])
    with pytest.raises(ValueError, match="relative_depths, or none"):
        PoseBatch.from_results([poses[0], replace(poses[2], relative_depths=None)])


@pytest.mark.parametrize(
    ("depths", "error"),
    [
        (np.zeros((_COUNT, _K - 1)), ValueError),
        (np.zeros((_COUNT, _K), dtype=np.int64), TypeError),
        (np.full((_COUNT, _K), np.nan), ValueError),
    ],
    ids=["shape", "type", "not finite"],
)
def test_unusable_relative_depths_are_refused(depths: np.ndarray, error: type[Exception]) -> None:
    with pytest.raises(error, match="(?i)relative depths"):
        _batch(relative_depths=depths)


def test_3d_poses_have_no_relative_depths() -> None:
    with pytest.raises(ValueError, match="3D ones hold their depth"):
        PoseResult.create(COCO_17, SpatialCoordinateSpace(), np.zeros((1, _K, 3)), relative_depths=np.zeros((1, _K)))


def test_a_batch_is_the_sequence_of_its_images() -> None:
    poses: ImagePoses = _batch()
    assert len(poses) == 3
    assert poses.person_count == _COUNT
    np.testing.assert_array_equal(poses.image_indices, [0, 0, 2, 2, 2])
    third: PoseResult[ImageCoordinateSpace] = poses[-1]
    assert np.shares_memory(third.coordinates, poses.coordinates)
    np.testing.assert_array_equal(third.coordinates, poses.coordinates[2:5])
    np.testing.assert_array_equal(_boxes(third), _boxes(poses)[2:5])
    assert third.space.width == 120
    assert third.space.pixel_origin is PixelOrigin.PIXEL_CENTER
    assert [len(image) for image in poses] == [2, 0, 3]
    with pytest.raises(IndexError):
        _ = poses[3]


@pytest.mark.parametrize("index", [slice(1, 3), slice(None, None, -1), slice(0, 0)], ids=str)
def test_slices_are_batches_of_their_images(index: slice) -> None:
    poses: ImagePoses = _batch()
    part: ImagePoses = poses[index]
    assert part.spaces == poses.spaces[index]
    assert len(part) == len(part.spaces)
    for image, expected in zip(part, list(poses)[index], strict=True):
        np.testing.assert_array_equal(image.coordinates, expected.coordinates)
        np.testing.assert_array_equal(_boxes(image), _boxes(expected))


def test_select_applies_rows_to_every_array_and_keeps_every_image() -> None:
    poses: ImagePoses = _batch()
    rows = np.asarray([1, 4, 2], dtype=np.int64)
    kept: ImagePoses = poses.select(rows)
    np.testing.assert_array_equal(kept.coordinates, poses.coordinates[rows])
    np.testing.assert_array_equal(kept.scores, poses.scores[rows])
    np.testing.assert_array_equal(_boxes(kept), _boxes(poses)[rows])
    assert kept.track_ids is not None and kept.person_scores is not None
    assert kept.track_ids.tolist() == [2, 3, 1]
    np.testing.assert_array_equal(kept.row_groups.counts, [1, 0, 2])
    assert kept.spaces == poses.spaces
    mask = np.asarray([False, True, False, False, True], dtype=np.bool_)
    np.testing.assert_array_equal(poses.select(mask).coordinates, poses.coordinates[[1, 4]])
    with pytest.raises(ValueError):
        poses.select(np.asarray([2, 0], dtype=np.int64))
    for outside in ([-1], [1, -1], [5]):
        with pytest.raises(IndexError):
            poses.select(np.asarray(outside, dtype=np.int64))


def test_images_select_as_the_batch_does() -> None:
    poses: ImagePoses = _batch()
    np.testing.assert_array_equal(
        poses[2].select_keypoints(BodyPart.HEAD).coordinates, poses.select_keypoints(BodyPart.HEAD).coordinates[2:5]
    )
    np.testing.assert_array_equal(poses[2].keypoint_bounds()[0], poses.keypoint_bounds()[0][2:5])


def test_results_of_single_images_pack_into_a_batch() -> None:
    frames = [
        _frame([1, 2], 1.0),
        PoseResult.empty(COCO_17, ImageCoordinateSpace(width=64, height=48)),
        _frame([2], 3.0),
    ]
    poses: ImagePoses = PoseBatch.from_results(frames)
    np.testing.assert_array_equal(poses.row_groups.counts, [2, 0, 1])
    assert poses.track_ids is not None
    assert poses.track_ids.tolist() == [1, 2, 2]
    for image, frame in zip(poses, frames, strict=True):
        np.testing.assert_array_equal(image.coordinates, frame.coordinates)


def test_results_that_do_not_fit_together_are_rejected() -> None:
    with pytest.raises(ValueError, match="at least one"):
        PoseBatch.from_results([])
    with pytest.raises(ValueError, match="layout"):
        PoseBatch.from_results(
            [_frame([1], 1.0), PoseResult.empty(HALPE_26, ImageCoordinateSpace(width=64, height=48))]
        )
    with pytest.raises(ValueError, match="track_ids"):
        PoseBatch.from_results([_frame([1], 1.0), replace(_frame([1], 1.0), track_ids=None)])


def test_track_ids_are_unique_within_an_image_only() -> None:
    _batch(track_ids=np.asarray([1, 2, 1, 2, 3], dtype=np.int64))
    with pytest.raises(ValueError, match="unique"):
        _batch(track_ids=np.asarray([1, 1, 2, 3, 4], dtype=np.int64))


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"coordinates": np.zeros((_COUNT, 3, 2))}, ValueError),
        ({"scores": np.zeros((_COUNT, 3))}, ValueError),
        ({"row_groups": RowGroups.from_counts(np.asarray([2, 3], dtype=np.int64))}, ValueError),
        ({"row_groups": RowGroups.from_counts(np.asarray([2, 0, 2], dtype=np.int64))}, ValueError),
        ({"boxes": Boxes2D(np.zeros((2, 4)), Box2DFormat.XYXY)}, ValueError),
        ({"person_scores": np.zeros(2)}, ValueError),
        ({"coordinates": np.full((_COUNT, _K, 2), np.nan)}, ValueError),
    ],
)
def test_invalid_batches_are_rejected(changes: dict[str, object], error: type[Exception]) -> None:
    with pytest.raises(error):
        _batch(**changes)
