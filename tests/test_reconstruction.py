from dataclasses import replace

import numpy as np
import pytest
from array_type import FloatArray, IndexArray
from array_utility import RowGroups

from pose_estimation import (
    COCO_17,
    HAND_21,
    BodyProportions,
    CocoKeypoint,
    ImageCoordinateSpace,
    PixelOrigin,
    PoseBatch,
    SpatialCoordinateSpace,
    SpatialPoseReconstructor,
    SpatialReference,
)

type ImagePoses = PoseBatch[ImageCoordinateSpace]
type SpatialPoses = PoseBatch[SpatialCoordinateSpace]

_HIPS: list[int] = [CocoKeypoint.LEFT_HIP, CocoKeypoint.RIGHT_HIP]
_CAMERAS: FloatArray = np.asarray(
    [[[900.0, 0.0, 320.0], [0.0, 950.0, 240.0], [0.0, 0.0, 1.0]], [[500.0, 2.0, 400.0], [0.0, 500.0, 300.0], [0, 0, 1]]]
)
_ROW_GROUPS: RowGroups = RowGroups.from_counts(np.asarray([2, 1], dtype=np.int64))
_IMAGES: IndexArray = np.asarray([0, 0, 1], dtype=np.intp)
_ROOTS: FloatArray = np.asarray([[-0.5, 0.1, 3.0], [1.0, 0.2, 6.0], [0.0, 0.0, 4.0]])


def _bodies() -> FloatArray:
    """
    Three persons in meters around their hips, with limbs of the standard lengths in random directions.
    """
    generator: np.random.Generator = np.random.default_rng(0)
    segments, lengths = BodyProportions().segments(COCO_17)
    bodies: FloatArray = generator.uniform(-0.3, 0.3, (3, COCO_17.size, 3))
    bodies[:, CocoKeypoint.LEFT_HIP] = [0.12, 0.0, 0.05]
    bodies[:, CocoKeypoint.RIGHT_HIP] = [-0.12, 0.0, -0.05]
    parts: list[tuple[int, int, float]] = [
        (start, end, length) for (start, end), length in zip(segments.tolist(), lengths.tolist(), strict=True)
    ]
    # From the hips outwards: the shoulders come before the arms.
    torso: list[tuple[int, int, float]] = [(end, start, length) for start, end, length in parts if end in _HIPS]
    for start, end, length in [*torso, *(part for part in parts if part[1] not in _HIPS)]:
        directions: FloatArray = generator.normal(size=(3, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        bodies[:, end] = bodies[:, start] + directions * length
    return bodies


def _poses(coordinates: FloatArray, depths: FloatArray, **changes: object) -> ImagePoses:
    values: dict[str, object] = {
        "layout": COCO_17,
        "coordinates": coordinates,
        "scores": np.ones(depths.shape),
        "is_valid": np.ones(depths.shape, dtype=np.bool_),
        "row_groups": _ROW_GROUPS,
        "spaces": ImageCoordinateSpace.of_sizes(np.asarray([(640, 480), (800, 600)], dtype=np.int64)),
        "relative_depths": depths,
        "person_scores": np.asarray([0.9, 0.8, 0.7]),
        "track_ids": np.asarray([4, 5, 4], dtype=np.int64),
    }
    values.update(changes)
    return PoseBatch(**values)  # type: ignore[arg-type]


def _seen(bodies: FloatArray, **changes: object) -> ImagePoses:
    """
    Project the persons into the cameras of their images.
    """
    projected: FloatArray = np.einsum("nij,nkj->nki", _CAMERAS[_IMAGES], bodies + _ROOTS[:, np.newaxis])
    return _poses(projected[:, :, :2] / projected[:, :, 2:], bodies[:, :, 2], **changes)


def test_a_camera_and_the_body_size_give_the_place_of_every_person() -> None:
    bodies: FloatArray = _bodies()
    poses: SpatialPoses = SpatialPoseReconstructor().reconstruct(_seen(bodies), _CAMERAS)
    np.testing.assert_allclose(poses.coordinates, bodies + _ROOTS[:, np.newaxis], atol=1e-9)
    assert poses.is_valid.all()
    assert [space.reference for space in poses.spaces] == [SpatialReference.CAMERA] * 2
    np.testing.assert_array_equal(poses.row_groups.offsets, _ROW_GROUPS.offsets)
    assert poses.person_scores is not None and poses.track_ids is not None
    np.testing.assert_array_equal(poses.person_scores, [0.9, 0.8, 0.7])
    np.testing.assert_array_equal(poses.track_ids, [4, 5, 4])


def test_one_camera_serves_all_images() -> None:
    poses: ImagePoses = _seen(_bodies())
    reconstructor: SpatialPoseReconstructor = SpatialPoseReconstructor()
    shared: SpatialPoses = reconstructor.reconstruct(poses, _CAMERAS[0])
    repeated: SpatialPoses = reconstructor.reconstruct(poses, _CAMERAS[[0, 0]])
    np.testing.assert_array_equal(shared.coordinates, repeated.coordinates)


def test_sizes_and_distances_are_proportional_to_the_stature() -> None:
    bodies: FloatArray = _bodies()
    seen: ImagePoses = _seen(bodies)
    assert seen.relative_depths is not None
    taller: SpatialPoses = SpatialPoseReconstructor(body=BodyProportions(stature=3.4)).reconstruct(
        replace(seen, relative_depths=2.0 * seen.relative_depths), _CAMERAS
    )
    np.testing.assert_allclose(taller.coordinates, 2.0 * (bodies + _ROOTS[:, np.newaxis]), atol=1e-9)


def test_known_distances_need_no_body_size() -> None:
    bodies: FloatArray = _bodies()
    poses: SpatialPoses = SpatialPoseReconstructor(body=BodyProportions(stature=1.0)).reconstruct(
        _seen(bodies), _CAMERAS, _ROOTS[:, 2]
    )
    np.testing.assert_allclose(poses.coordinates, bodies + _ROOTS[:, np.newaxis], atol=1e-9)
    unknown: SpatialPoses = SpatialPoseReconstructor().reconstruct(
        _seen(bodies), _CAMERAS, np.asarray([3.0, np.nan, -1.0])
    )
    np.testing.assert_array_equal(unknown.is_valid.any(axis=1), [True, False, False])


def test_without_a_camera_poses_lie_around_their_hips() -> None:
    bodies: FloatArray = _bodies()
    pixels: FloatArray = bodies[:, :, :2] * np.asarray([50.0, 200.0, 120.0])[:, None, None] + 300.0
    # Depths from a point other than the hips give the same pose.
    poses: SpatialPoses = SpatialPoseReconstructor().reconstruct(_poses(pixels, bodies[:, :, 2] + 0.3))
    np.testing.assert_allclose(poses.coordinates, bodies, atol=1e-9)
    assert poses.spaces[0].reference is SpatialReference.ROOT_RELATIVE


def test_pixel_corners_are_half_a_pixel_off() -> None:
    seen: ImagePoses = _seen(_bodies())
    corners: ImagePoses = replace(
        seen,
        coordinates=seen.coordinates + 0.5,
        spaces=tuple(replace(space, pixel_origin=PixelOrigin.PIXEL_CORNER) for space in seen.spaces),
    )
    reconstructor: SpatialPoseReconstructor = SpatialPoseReconstructor()
    np.testing.assert_allclose(
        reconstructor.reconstruct(corners, _CAMERAS).coordinates,
        reconstructor.reconstruct(seen, _CAMERAS).coordinates,
        atol=1e-9,
    )


def test_unreliable_keypoints_do_not_tell_the_size() -> None:
    bodies: FloatArray = _bodies()
    seen: ImagePoses = _seen(bodies)
    coordinates: FloatArray = seen.coordinates.copy()
    scores: FloatArray = np.ones(seen.scores.shape)
    # A wrist far off, an elbow not found, and a person whose keypoints are all unreliable.
    coordinates[0, CocoKeypoint.LEFT_WRIST] += 300.0
    scores[0, CocoKeypoint.LEFT_WRIST] = 0.1
    is_valid = np.ones(seen.scores.shape, dtype=np.bool_)
    is_valid[1, CocoKeypoint.RIGHT_ELBOW] = False
    coordinates[1, CocoKeypoint.RIGHT_ELBOW] = np.nan
    scores[2] = 0.1
    poses: SpatialPoses = SpatialPoseReconstructor().reconstruct(
        replace(seen, coordinates=coordinates, scores=scores, is_valid=is_valid), _CAMERAS
    )
    expected: FloatArray = bodies + _ROOTS[:, np.newaxis]
    kept: list[int] = [keypoint for keypoint in CocoKeypoint if keypoint is not CocoKeypoint.LEFT_WRIST]
    np.testing.assert_allclose(poses.coordinates[0, kept], expected[0, kept], atol=1e-9)
    assert poses.is_valid[0, CocoKeypoint.LEFT_WRIST]
    np.testing.assert_array_equal(poses.is_valid[1], is_valid[1])
    np.testing.assert_allclose(poses.coordinates[1, is_valid[1]], expected[1, is_valid[1]], atol=1e-9)
    assert not poses.is_valid[2].any()


def test_no_person_gives_no_pose() -> None:
    poses: ImagePoses = _seen(_bodies()).select(np.empty(0, dtype=np.int64))
    for cameras in (None, _CAMERAS):
        reconstructed: SpatialPoses = SpatialPoseReconstructor().reconstruct(poses, cameras)
        assert reconstructed.coordinates.shape == (0, COCO_17.size, 3)
        assert len(reconstructed) == 2


def test_unusable_arguments_are_refused() -> None:
    seen: ImagePoses = _seen(_bodies())
    reconstructor: SpatialPoseReconstructor = SpatialPoseReconstructor()
    with pytest.raises(ValueError, match="no relative depths"):
        reconstructor.reconstruct(replace(seen, relative_depths=None))
    with pytest.raises(ValueError, match="need camera_matrices"):
        reconstructor.reconstruct(seen, root_depths=np.ones(3))
    with pytest.raises(ValueError, match="root_depths must have shape"):
        reconstructor.reconstruct(seen, _CAMERAS, np.ones(2))
    with pytest.raises(ValueError, match="camera_matrices must have shape"):
        reconstructor.reconstruct(seen, np.repeat(_CAMERAS, 2, axis=0))
    with pytest.raises(ValueError, match="invertible"):
        reconstructor.reconstruct(seen, np.zeros((3, 3)))
    with pytest.raises(ValueError, match="lacks"):
        BodyProportions().segments(HAND_21)
    with pytest.raises(ValueError, match="positive and finite"):
        BodyProportions(stature=0.0)
    with pytest.raises(ValueError, match="minimum_score"):
        SpatialPoseReconstructor(minimum_score=float("nan"))
