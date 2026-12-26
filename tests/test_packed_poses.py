import numpy as np
import pytest
import torch
from array_type import FloatArray
from geometry import Box2DFormat

from pose_estimation import COCO_17, PixelOrigin
from pose_estimation.poses import PackedPoseBatch
from pose_estimation.tensors import PoseTensors

_RNG: np.random.Generator = np.random.default_rng(0)
_COUNT: int = 5
_K: int = COCO_17.size


def _packed(**changes: object) -> PackedPoseBatch:
    values: dict[str, object] = {
        "layout": COCO_17,
        "coordinates": _RNG.uniform(0.0, 100.0, (_COUNT, _K, 2)),
        "scores": _RNG.uniform(0.0, 1.0, (_COUNT, _K)),
        "is_valid": np.ones((_COUNT, _K), dtype=bool),
        "offsets": np.asarray([0, 2, 2, 5], dtype=np.intp),
        "image_sizes": np.asarray([(100.0, 80.0), (50.0, 60.0), (120.0, 90.0)]),
        "boxes": np.tile(np.asarray([1.0, 2.0, 11.0, 22.0]), (_COUNT, 1)),
        "person_scores": np.linspace(0.5, 0.9, _COUNT),
    }
    values.update(changes)
    return PackedPoseBatch(**values)  # type: ignore[arg-type]


def test_images_view_their_slices_of_the_packed_arrays() -> None:
    poses: PackedPoseBatch = _packed()
    assert len(poses) == _COUNT
    assert poses.image_count == 3
    np.testing.assert_array_equal(poses.person_counts, [2, 0, 3])
    np.testing.assert_array_equal(poses.image_indices, [0, 0, 2, 2, 2])
    third = poses.image(2)
    np.testing.assert_array_equal(third.coordinates, poses.coordinates[2:5])
    assert third.space.width == 120.0
    assert third.space.pixel_origin is PixelOrigin.PIXEL_CENTER
    assert len(poses.image(1).coordinates) == 0
    assert len(poses.images()) == 3
    with pytest.raises(IndexError):
        poses.image(3)


def test_boxes_convert_to_any_format() -> None:
    poses: PackedPoseBatch = _packed()
    xywh: FloatArray | None = poses.boxes_in(Box2DFormat.XYWH)
    assert xywh is not None
    np.testing.assert_allclose(xywh[0], [1.0, 2.0, 10.0, 20.0])
    assert _packed(boxes=None).boxes_in(Box2DFormat.XYWH) is None


def test_arrays_are_read_only() -> None:
    poses: PackedPoseBatch = _packed()
    with pytest.raises(ValueError, match="read-only"):
        poses.coordinates[0, 0, 0] = 1.0


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"coordinates": np.zeros((_COUNT, 3, 2))}, ValueError),
        ({"coordinates": np.zeros((_COUNT, _K, 2), dtype=np.int64)}, TypeError),
        ({"is_valid": np.ones((_COUNT, _K), dtype=np.int64)}, TypeError),
        ({"scores": np.zeros((_COUNT, 3))}, ValueError),
        ({"offsets": np.asarray([0, 3, 2, 5], dtype=np.intp)}, ValueError),
        ({"offsets": np.asarray([0, 2, 2, 4], dtype=np.intp)}, ValueError),
        ({"image_sizes": np.ones((2, 2))}, ValueError),
        ({"image_sizes": np.zeros((3, 2))}, ValueError),
        ({"boxes": np.zeros((_COUNT, 3))}, ValueError),
        ({"person_scores": np.zeros(2)}, ValueError),
        ({"coordinates": np.full((_COUNT, _K, 2), np.nan)}, ValueError),
    ],
)
def test_invalid_batches_are_rejected(changes: dict[str, object], error: type[Exception]) -> None:
    with pytest.raises(error):
        _packed(**changes)


def _tensors(**changes: object) -> PoseTensors:
    values: dict[str, object] = {
        "layout": COCO_17,
        "coordinates": torch.rand(_COUNT, _K, 2, dtype=torch.float64) * 50,
        "scores": torch.rand(_COUNT, _K),
        "is_valid": torch.rand(_COUNT, _K) > 0.3,
        "offsets": torch.tensor([0, 2, 2, 5]),
        "image_sizes": ((100, 80), (50, 60), (120, 90)),
        "boxes": torch.tensor([[5.0, 6.0, 10.0, 20.0]], dtype=torch.float64).expand(_COUNT, -1),
        "box_format": Box2DFormat.UVWH,
        "person_scores": torch.linspace(0.5, 0.9, _COUNT),
    }
    values.update(changes)
    return PoseTensors(**values)  # type: ignore[arg-type]


def test_offsets_and_image_indices_round_trip_on_the_device() -> None:
    indices: torch.Tensor = torch.tensor([0, 0, 2, 2, 2])
    offsets: torch.Tensor = PoseTensors.offsets_of(indices, 3)
    np.testing.assert_array_equal(offsets.numpy(), [0, 2, 2, 5])
    np.testing.assert_array_equal(_tensors(offsets=offsets).image_indices.numpy(), indices.numpy())
    np.testing.assert_array_equal(PoseTensors.offsets_of(torch.zeros(0, dtype=torch.int64), 2).numpy(), [0, 0, 0])


def test_packing_moves_to_numpy_with_nan_for_missing_keypoints_and_xyxy_boxes() -> None:
    tensors: PoseTensors = _tensors()
    packed: PackedPoseBatch = tensors.to_packed()
    valid: np.ndarray = tensors.is_valid.numpy()
    np.testing.assert_allclose(packed.coordinates[valid], tensors.coordinates.numpy()[valid])
    assert np.isnan(packed.coordinates[~valid]).all()
    assert (packed.scores[~valid] == 0.0).all()
    assert packed.boxes is not None
    np.testing.assert_allclose(packed.boxes[0], [0.0, -4.0, 10.0, 16.0])
    np.testing.assert_array_equal(packed.offsets, [0, 2, 2, 5])
    xyxy: torch.Tensor | None = tensors.boxes_in(Box2DFormat.XYXY)
    assert xyxy is not None
    np.testing.assert_allclose(xyxy[0].numpy(), [0.0, -4.0, 10.0, 16.0])


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"coordinates": torch.zeros(_COUNT, 3, 2)}, ValueError),
        ({"coordinates": torch.zeros(_COUNT, _K, 2, dtype=torch.int64)}, TypeError),
        ({"is_valid": torch.ones(_COUNT, _K)}, TypeError),
        ({"offsets": torch.tensor([0, 2, 5])}, ValueError),
        ({"offsets": torch.tensor([0, 2, 2, 5], dtype=torch.int32)}, ValueError),
        ({"boxes": torch.zeros(_COUNT, 3)}, ValueError),
        ({"person_scores": torch.zeros(2)}, ValueError),
    ],
)
def test_invalid_tensors_are_rejected(changes: dict[str, object], error: type[Exception]) -> None:
    with pytest.raises(error):
        _tensors(**changes)
