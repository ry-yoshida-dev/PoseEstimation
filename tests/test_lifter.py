import tracemalloc
from dataclasses import replace

import numpy as np
import pytest
import torch
from array_type import BoolArray, FloatArray, IntegerArray
from inference_engine import Device, Precision, RuntimeSettings, TorchDevicePlacement, TorchModelRuntime
from license_kit import UNDECLARED_LICENSE
from model_downloader import WeightsSettings
from motionbert_reference import MotionBertReference

from pose_estimation import (
    COCO_17,
    HUMAN36M_17,
    Human36mKeypoint,
    ImageCoordinateSpace,
    PoseBatch,
    PoseResult,
    SpatialReference,
)
from pose_estimation.models.lifting import (
    LifterSettings,
    MotionBertArchitecture,
    MotionBertLifter,
    MotionBertNormalization,
    MotionBertParameters,
)
from pose_estimation.models.lifting.network import DSTformer
from pose_estimation.presets import LIFTER_PRESETS

_CLIP: int = 9
_IMAGE: tuple[float, float] = (640.0, 360.0)
_MODEL: torch.nn.Module = MotionBertReference.dstformer(
    dim_feat=16, dim_rep=16, depth=2, num_heads=2, mlp_ratio=2.0, max_length=_CLIP
)


_ARCHITECTURE: MotionBertArchitecture = MotionBertArchitecture(
    dim_feat=16, dim_rep=16, depth=2, num_heads=2, mlp_ratio=2.0, max_length=_CLIP
)


def _port() -> DSTformer:
    port: DSTformer = DSTformer(_ARCHITECTURE)
    port.load_state_dict(_MODEL.state_dict(), strict=True)
    return port.eval()


def _lifter(
    normalization: MotionBertNormalization = MotionBertNormalization.BOUNDING_SQUARE,
    is_flip_test: bool = True,
    is_root_relative: bool = True,
    batch_size: int = 32,
) -> MotionBertLifter:
    settings: LifterSettings = LifterSettings(
        weights=WeightsSettings(name="stand-in"),
        parameters=MotionBertParameters(
            architecture=_ARCHITECTURE,
            normalization=normalization,
            is_flip_test=is_flip_test,
            is_root_relative=is_root_relative,
            clip_length=_CLIP,
        ),
        execution=RuntimeSettings(batch_size=batch_size),
    )
    placement: TorchDevicePlacement = TorchDevicePlacement(Device.CPU, Precision.FLOAT32)
    return MotionBertLifter(
        settings=settings,
        model=TorchModelRuntime(_port(), placement, ("motion",), ("pose3d",)),
        license=UNDECLARED_LICENSE,
    )


def _track(frames: int, seed: int) -> FloatArray:
    """Pixel keypoints with confidence of one moving person, shape (T, 17, 3)."""
    generator: np.random.Generator = np.random.default_rng(seed)
    skeleton: FloatArray = generator.uniform(-60.0, 60.0, (1, 17, 2)) * np.asarray([1.0, 2.0])
    drift: FloatArray = np.cumsum(generator.normal(0.0, 3.0, (frames, 1, 2)), axis=0)
    jitter: FloatArray = generator.normal(0.0, 1.5, (frames, 17, 2))
    coordinates: FloatArray = skeleton + drift + jitter + np.asarray([320.0, 180.0])
    scores: FloatArray = generator.uniform(0.3, 1.0, (frames, 17, 1))
    return np.concatenate([coordinates, scores], axis=-1)


def _lift(lifter: MotionBertLifter, tracks: list[FloatArray]) -> FloatArray:
    stacked: FloatArray = np.stack(tracks)
    result: torch.Tensor = lifter.lift_tensors(
        torch.from_numpy(stacked[..., :2]), torch.from_numpy(stacked[..., 2]), _IMAGE
    )
    lifted: FloatArray = result.double().numpy()
    return lifted


@pytest.mark.parametrize("is_flip_test", [True, False])
@pytest.mark.parametrize("is_root_relative", [True, False])
@pytest.mark.parametrize("frames", [_CLIP, 4, 2 * _CLIP + 5])
def test_lifting_matches_infer_wild(is_flip_test: bool, is_root_relative: bool, frames: int) -> None:
    track: FloatArray = _track(frames, seed=frames)
    lifter: MotionBertLifter = _lifter(is_flip_test=is_flip_test, is_root_relative=is_root_relative)
    expected: FloatArray = MotionBertReference.infer_wild(_MODEL, track, _CLIP, is_flip_test, is_root_relative, None)
    np.testing.assert_allclose(_lift(lifter, [track])[0], expected, atol=1e-5)


def test_image_normalization_matches_infer_wild_pixel_mode() -> None:
    track: FloatArray = _track(2 * _CLIP + 3, seed=7)
    lifter: MotionBertLifter = _lifter(MotionBertNormalization.IMAGE)
    expected: FloatArray = MotionBertReference.infer_wild(_MODEL, track, _CLIP, True, True, _IMAGE)
    np.testing.assert_allclose(_lift(lifter, [track])[0], expected, atol=1e-3)


def test_tracks_and_chunks_batch_like_separate_runs() -> None:
    tracks: list[FloatArray] = [_track(2 * _CLIP + 4, seed=seed) for seed in range(3)]
    together: FloatArray = _lift(_lifter(batch_size=4), tracks)
    for index, track in enumerate(tracks):
        expected: FloatArray = MotionBertReference.infer_wild(_MODEL, track, _CLIP, True, True, None)
        np.testing.assert_allclose(together[index], expected, atol=1e-5)


def test_unknown_keypoints_do_not_set_the_bounding_square() -> None:
    track: FloatArray = _track(12, seed=3)
    track[2, 5, 2] = 0.0
    track[2, 5, :2] = (5000.0, -5000.0)
    expected: FloatArray = MotionBertReference.infer_wild(_MODEL, track, _CLIP, True, True, None)
    np.testing.assert_allclose(_lift(_lifter(), [track])[0], expected, atol=1e-5)


@pytest.mark.parametrize("known", [0, 3])
def test_tracks_with_fewer_than_four_known_keypoints_enter_as_zeros(known: int) -> None:
    track: FloatArray = _track(5, seed=1)
    track[..., 2] = 0.0
    track.reshape(-1, 3)[:known, 2] = 0.9
    np.testing.assert_array_equal(MotionBertReference.crop_scale(track), 0.0)
    expected: FloatArray = MotionBertReference.infer_wild(_MODEL, track, _CLIP, True, True, None)
    np.testing.assert_allclose(_lift(_lifter(), [track])[0], expected, atol=1e-5)


def test_degenerate_tracks_enter_as_zeros() -> None:
    track: FloatArray = _track(5, seed=2)
    track[..., :2] = (100.0, 50.0)
    np.testing.assert_array_equal(MotionBertReference.crop_scale(track), 0.0)
    expected: FloatArray = MotionBertReference.infer_wild(_MODEL, track, _CLIP, True, False, None)
    np.testing.assert_allclose(_lift(_lifter(is_root_relative=False), [track])[0], expected, atol=1e-5)


def _video(track_ids: list[IntegerArray]) -> PoseBatch[ImageCoordinateSpace]:
    space: ImageCoordinateSpace = ImageCoordinateSpace(width=_IMAGE[0], height=_IMAGE[1])
    tracks: dict[int, FloatArray] = {7: _track(len(track_ids), seed=7), 3: _track(len(track_ids), seed=3)}
    frames: list[PoseResult[ImageCoordinateSpace]] = []
    for time, ids in enumerate(track_ids):
        rows: list[int] = [int(track_id) for track_id in ids]
        values: FloatArray = np.stack([tracks[track_id][time] for track_id in rows]) if rows else np.zeros((0, 17, 3))
        frames.append(PoseResult.create(HUMAN36M_17, space, values[..., :2], scores=values[..., 2], track_ids=ids))
    return PoseBatch.from_results(frames)


def test_lift_lifts_each_track_over_its_span() -> None:
    both: IntegerArray = np.asarray([7, 3], dtype=np.int64)
    late: IntegerArray = np.asarray([3], dtype=np.int64)
    frames: PoseBatch[ImageCoordinateSpace] = _video([late, late, both, both, both])
    lifter: MotionBertLifter = _lifter()
    lifted = lifter.lift(frames)
    assert lifted.spaces[0].reference is SpatialReference.ROOT_RELATIVE
    assert lifted.spaces[0].root is Human36mKeypoint.ROOT
    assert lifted.spaces[0].length_unit is None
    assert lifted.row_groups is frames.row_groups
    assert lifted.track_ids is not None
    for track_id, first in ((3, 0), (7, 2)):
        expected: FloatArray = MotionBertReference.infer_wild(
            _MODEL, _track(5, seed=track_id)[first:], _CLIP, True, True, None
        )
        np.testing.assert_allclose(lifted.coordinates[lifted.track_ids == track_id], expected, atol=1e-5)
    assert _lifter(is_root_relative=False).output_space.reference is SpatialReference.CAMERA


def test_tracks_of_different_spans_and_gaps_match_separate_runs() -> None:
    late: IntegerArray = np.asarray([3], dtype=np.int64)
    early: IntegerArray = np.asarray([7], dtype=np.int64)
    nobody: IntegerArray = np.zeros(0, dtype=np.int64)
    # Track 7 is in the frames 0, 1 and 3, track 3 in the frames 3 and 5: spans of 4 and 3 frames.
    both: IntegerArray = np.asarray([3, 7], dtype=np.int64)
    lifted = _lifter().lift(_video([early, early, nobody, both, nobody, late]))
    assert lifted.track_ids is not None
    np.testing.assert_array_equal(lifted.track_ids, [7, 7, 3, 7, 3])
    for track_id, seen in ((7, [0, 1, 3]), (3, [3, 5])):
        span: FloatArray = np.zeros((seen[-1] - seen[0] + 1, 17, 3))
        span[..., :2] = np.nan
        offsets: IntegerArray = np.asarray(seen) - seen[0]
        span[offsets] = _track(6, seed=track_id)[seen]
        expected: FloatArray = _lift(_lifter(), [span])[0][offsets]
        np.testing.assert_allclose(lifted.coordinates[lifted.track_ids == track_id], expected, atol=1e-6)


def test_lifting_short_tracks_of_a_long_video_needs_memory_for_the_tracks_only() -> None:
    frames: PoseBatch[ImageCoordinateSpace] = replace(
        _video([np.asarray([7], dtype=np.int64)] * 1500), track_ids=np.arange(1500, dtype=np.int64) // 3
    )
    lifter: MotionBertLifter = _lifter()
    tracemalloc.start()
    lifted = lifter.lift(frames)
    peak: int = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert lifted.is_valid.all()
    # 500 tracks x 1500 frames x 17 keypoints x 3 coordinates would take 306 MB.
    assert peak < 20e6


def test_persons_never_located_are_not_given_a_valid_pose() -> None:
    present: IntegerArray = np.asarray([7, 3], dtype=np.int64)
    frames: PoseBatch[ImageCoordinateSpace] = _video([present, present])
    is_valid: BoolArray = np.asarray(frames.track_ids == 7)[:, None] & np.ones(17, dtype=np.bool_)
    is_valid[1, :3] = True  # Three keypoints of track 3 in its first frame, too few to place a person.
    lifted = _lifter().lift(replace(frames, is_valid=is_valid))
    np.testing.assert_array_equal(lifted.is_valid.all(axis=1), [True, False, True, False])
    np.testing.assert_array_equal(lifted.is_valid.any(axis=1), [True, False, True, False])
    assert np.isnan(lifted.coordinates[1::2]).all()


def test_confidences_above_one_enter_as_one() -> None:
    present: IntegerArray = np.asarray([7], dtype=np.int64)
    frames: PoseBatch[ImageCoordinateSpace] = _video([present] * 5)
    lifter: MotionBertLifter = _lifter(MotionBertNormalization.IMAGE)
    certain = lifter.lift(replace(frames, scores=np.ones_like(frames.scores)))
    excessive = lifter.lift(replace(frames, scores=np.full_like(frames.scores, 9.0)))
    np.testing.assert_array_equal(excessive.coordinates, certain.coordinates)
    np.testing.assert_array_equal(excessive.scores, 9.0)


def test_lift_validates_its_input() -> None:
    space: ImageCoordinateSpace = ImageCoordinateSpace(width=_IMAGE[0], height=_IMAGE[1])
    coco: PoseResult[ImageCoordinateSpace] = PoseResult.create(
        COCO_17, space, np.zeros((1, 17, 2)), track_ids=np.asarray([1], dtype=np.int64)
    )
    with pytest.raises(ValueError, match="human36m"):
        _lifter().lift(PoseBatch.from_results([coco]))
    present: IntegerArray = np.asarray([3], dtype=np.int64)
    with pytest.raises(ValueError, match="track_ids"):
        _lifter().lift(replace(_video([present]), track_ids=None))
    other: ImageCoordinateSpace = ImageCoordinateSpace(width=10, height=10)
    with pytest.raises(ValueError, match="share one"):
        _lifter().lift(replace(_video([present, present]), spaces=(space, other)))


def test_tensor_shapes_are_validated() -> None:
    with pytest.raises(ValueError, match="keypoints"):
        _lifter().lift_tensors(torch.zeros((1, 4, 16, 2)), torch.zeros((1, 4, 16)), _IMAGE)
    with pytest.raises(ValueError, match="scores"):
        _lifter().lift_tensors(torch.zeros((1, 4, 17, 2)), torch.zeros((1, 3, 17)), _IMAGE)


def test_settings_validation() -> None:
    with pytest.raises(ValueError, match="clip_length"):
        MotionBertParameters(architecture=MotionBertArchitecture(max_length=27), clip_length=28)
    with pytest.raises(ValueError, match="batch_size"):
        LifterSettings(weights=WeightsSettings(name="motionbert-h36m"), execution=RuntimeSettings(batch_size=1))


def test_presets_hold_the_configs_of_motionbert() -> None:
    assert LIFTER_PRESETS.names() == ("lifting/motionbert/h36m", "lifting/motionbert/lite_h36m")
    full: MotionBertParameters = LIFTER_PRESETS.load("lifting/motionbert/h36m").parameters
    lite: MotionBertParameters = LIFTER_PRESETS.load("lifting/motionbert/lite_h36m").parameters
    assert (full.architecture.dim_feat, full.architecture.mlp_ratio, full.is_root_relative) == (512, 2.0, True)
    assert (lite.architecture.dim_feat, lite.architecture.mlp_ratio, lite.is_root_relative) == (256, 4.0, False)
    assert full.is_flip_test and lite.is_flip_test


@pytest.mark.parametrize("normalization", list(MotionBertNormalization))
@pytest.mark.parametrize("value", [0.0, 1e4, np.inf])
def test_unknown_keypoints_do_not_reach_the_model(normalization: MotionBertNormalization, value: float) -> None:
    present: IntegerArray = np.asarray([7], dtype=np.int64)
    frames: PoseBatch[ImageCoordinateSpace] = _video([present] * 5)
    is_valid: BoolArray = np.random.default_rng(0).random(frames.is_valid.shape) > 0.3
    unknown: BoolArray = ~is_valid[:, :, None]
    lifter: MotionBertLifter = _lifter(normalization)
    expected = lifter.lift(
        replace(frames, is_valid=is_valid, coordinates=np.where(unknown, np.nan, frames.coordinates))
    )
    lifted = lifter.lift(replace(frames, is_valid=is_valid, coordinates=np.where(unknown, value, frames.coordinates)))
    np.testing.assert_array_equal(lifted.coordinates, expected.coordinates)


@pytest.mark.parametrize("normalization", list(MotionBertNormalization))
@pytest.mark.parametrize("shape", [(0, 4), (2, 0)])
def test_no_tracks_or_no_frames_lift_to_nothing(normalization: MotionBertNormalization, shape: tuple[int, int]) -> None:
    lifted: torch.Tensor = _lifter(normalization).lift_tensors(
        torch.zeros((*shape, 17, 2)), torch.zeros((*shape, 17)), _IMAGE
    )
    assert tuple(lifted.shape) == (*shape, 17, 3)


@pytest.mark.parametrize("size", [(0.0, 10.0), (float("nan"), 10.0), (10.0, float("inf"))])
def test_the_image_normalization_needs_an_image_size(size: tuple[float, float]) -> None:
    keypoints: torch.Tensor = torch.zeros((1, 4, 17, 2))
    with pytest.raises(ValueError, match="image_size"):
        _lifter(MotionBertNormalization.IMAGE).lift_tensors(keypoints, torch.ones((1, 4, 17)), size)


@pytest.mark.parametrize("ratio", [float("nan"), float("inf"), 1e-6])
def test_the_hidden_width_must_exist(ratio: float) -> None:
    with pytest.raises(ValueError, match="positive and finite|hidden unit"):
        MotionBertArchitecture(mlp_ratio=ratio)
