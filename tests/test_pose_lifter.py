import numpy as np
import pytest
import torch
from array_type import FloatArray, IntegerArray
from inference_engine import Device, Precision, RuntimeKind, TorchGraphRuntime, TorchRuntime
from motionbert_reference import MotionBertReference

from pose_estimation import COCO_17, HUMAN36M_17, ImageCoordinateSpace, PoseBatch, PoseSequence, SpatialReference
from pose_estimation.models.lifting import (
    LifterMethod,
    LifterSettings,
    LiftingNormalization,
    MotionBertArchitecture,
    MotionBertParameters,
    PoseLifter,
)
from pose_estimation.models.lifting.methods.motionbert.network import DSTformer
from pose_estimation.presets import LIFTER_PRESETS

_CLIP: int = 9
_IMAGE: tuple[float, float] = (640.0, 360.0)
_MODEL: torch.nn.Module = MotionBertReference.dstformer(
    dim_feat=16, dim_rep=16, depth=2, num_heads=2, mlp_ratio=2.0, max_length=_CLIP
)


def _port() -> DSTformer:
    port: DSTformer = DSTformer(dim_feat=16, dim_rep=16, depth=2, num_heads=2, mlp_ratio=2.0, max_length=_CLIP)
    port.load_state_dict(_MODEL.state_dict(), strict=True)
    return port.eval()


def _lifter(
    normalization: LiftingNormalization = LiftingNormalization.BOUNDING_SQUARE,
    is_flip_test: bool = True,
    is_root_relative: bool = True,
    max_batch_size: int = 32,
) -> PoseLifter:
    graph: TorchGraphRuntime = TorchGraphRuntime(
        _port(), TorchRuntime(Device.CPU, Precision.FLOAT32), ("motion",), ("pose3d",)
    )
    return PoseLifter(
        graph=graph,
        normalization=normalization,
        is_flip_test=is_flip_test,
        is_root_relative=is_root_relative,
        clip_length=_CLIP,
        max_batch_size=max_batch_size,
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


def _lift(lifter: PoseLifter, tracks: list[FloatArray]) -> FloatArray:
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
    lifter: PoseLifter = _lifter(is_flip_test=is_flip_test, is_root_relative=is_root_relative)
    expected: FloatArray = MotionBertReference.infer_wild(_MODEL, track, _CLIP, is_flip_test, is_root_relative, None)
    np.testing.assert_allclose(_lift(lifter, [track])[0], expected, atol=1e-5)


def test_image_normalization_matches_infer_wild_pixel_mode() -> None:
    track: FloatArray = _track(2 * _CLIP + 3, seed=7)
    lifter: PoseLifter = _lifter(LiftingNormalization.IMAGE)
    expected: FloatArray = MotionBertReference.infer_wild(_MODEL, track, _CLIP, True, True, _IMAGE)
    np.testing.assert_allclose(_lift(lifter, [track])[0], expected, atol=1e-3)


def test_tracks_and_chunks_batch_like_separate_runs() -> None:
    tracks: list[FloatArray] = [_track(2 * _CLIP + 4, seed=seed) for seed in range(3)]
    together: FloatArray = _lift(_lifter(max_batch_size=4), tracks)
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


def _sequence(track_ids: list[IntegerArray | None]) -> PoseSequence[ImageCoordinateSpace]:
    space: ImageCoordinateSpace = ImageCoordinateSpace(width=_IMAGE[0], height=_IMAGE[1])
    tracks: dict[int, FloatArray] = {7: _track(len(track_ids), seed=7), 3: _track(len(track_ids), seed=3)}
    frames: list[PoseBatch[ImageCoordinateSpace]] = []
    for time, ids in enumerate(track_ids):
        rows: list[int] = [] if ids is None else [int(track_id) for track_id in ids]
        values: FloatArray = np.stack([tracks[track_id][time] for track_id in rows]) if rows else np.zeros((0, 17, 3))
        frames.append(PoseBatch.create(HUMAN36M_17, space, values[..., :2], scores=values[..., 2], track_ids=ids))
    return PoseSequence(frames=tuple(frames))


def test_lift_sequence_lifts_each_track_over_its_span() -> None:
    both: IntegerArray = np.asarray([7, 3], dtype=np.int64)
    late: IntegerArray = np.asarray([3], dtype=np.int64)
    sequence: PoseSequence[ImageCoordinateSpace] = _sequence([late, late, both, both, both])
    lifter: PoseLifter = _lifter()
    lifted = lifter.lift(sequence)
    assert lifted.space.reference is SpatialReference.ROOT_RELATIVE
    assert lifted.space.length_unit is None
    assert [len(frame) for frame in lifted.frames] == [1, 1, 2, 2, 2]
    track_3: FloatArray = np.stack(
        [frame.coordinates[int(np.flatnonzero(np.asarray(frame.track_ids) == 3)[0])] for frame in lifted.frames]
    )
    expected_3: FloatArray = MotionBertReference.infer_wild(_MODEL, _track(5, seed=3), _CLIP, True, True, None)
    np.testing.assert_allclose(track_3, expected_3, atol=1e-5)
    track_7: FloatArray = np.stack([frame.coordinates[0] for frame in lifted.frames[2:]])
    expected_7: FloatArray = MotionBertReference.infer_wild(_MODEL, _track(5, seed=7)[2:], _CLIP, True, True, None)
    np.testing.assert_allclose(track_7, expected_7, atol=1e-5)
    assert _lifter(is_root_relative=False).output_space.reference is SpatialReference.CAMERA


def test_lift_sequence_validates_its_input() -> None:
    space: ImageCoordinateSpace = ImageCoordinateSpace(width=_IMAGE[0], height=_IMAGE[1])
    coco: PoseBatch[ImageCoordinateSpace] = PoseBatch.create(
        COCO_17, space, np.zeros((1, 17, 2)), track_ids=np.asarray([1], dtype=np.int64)
    )
    with pytest.raises(ValueError, match="human36m"):
        _lifter().lift(PoseSequence(frames=(coco,)))
    with pytest.raises(ValueError):
        _lifter().lift(_sequence([None]))


def test_tensor_shapes_are_validated() -> None:
    with pytest.raises(ValueError, match="keypoints"):
        _lifter().lift_tensors(torch.zeros((1, 4, 16, 2)), torch.zeros((1, 4, 16)), _IMAGE)
    with pytest.raises(ValueError, match="scores"):
        _lifter().lift_tensors(torch.zeros((1, 4, 17, 2)), torch.zeros((1, 3, 17)), _IMAGE)


def test_lifter_arguments_are_validated() -> None:
    with pytest.raises(ValueError, match="too small"):
        _lifter(max_batch_size=1)


def test_settings_validation() -> None:
    with pytest.raises(ValueError, match="pytorch"):
        LifterSettings(weights="motionbert-h36m", runtime=RuntimeKind.ONNX)
    with pytest.raises(ValueError, match="clip_length"):
        LifterSettings(weights="motionbert-h36m", parameters={"architecture": {"max_length": 27}, "clip_length": 28})
    with pytest.raises(ValueError, match="clip_length"):
        MotionBertParameters(architecture=MotionBertArchitecture(max_length=27), clip_length=28)
    with pytest.raises(ValueError, match="blank"):
        LifterSettings(weights=" ")
    with pytest.raises(ValueError, match="max_batch_size"):
        LifterSettings(weights="motionbert-h36m", max_batch_size=1)


def _motionbert(settings: LifterSettings) -> MotionBertParameters:
    parameters: object = settings.build_parameters()
    assert isinstance(parameters, MotionBertParameters)
    return parameters


def test_presets_hold_the_configs_of_motionbert() -> None:
    assert LIFTER_PRESETS.names(LifterMethod.MOTIONBERT) == ("h36m", "lite_h36m")
    full: MotionBertParameters = _motionbert(LIFTER_PRESETS.load(LifterMethod.MOTIONBERT, "h36m"))
    lite: MotionBertParameters = _motionbert(LIFTER_PRESETS.load(LifterMethod.MOTIONBERT, "lite_h36m"))
    assert (full.architecture.dim_feat, full.architecture.mlp_ratio, full.is_root_relative) == (512, 2.0, True)
    assert (lite.architecture.dim_feat, lite.architecture.mlp_ratio, lite.is_root_relative) == (256, 4.0, False)
    assert full.is_flip_test and lite.is_flip_test
    assert LIFTER_PRESETS.weights_of(LifterMethod.MOTIONBERT, "h36m").name == "motionbert-h36m"
