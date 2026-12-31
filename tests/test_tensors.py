import numpy as np
import pytest
import torch
from geometry import Box2DFormat, Boxes2D
from inference_engine import TensorRowGroups

from pose_estimation import COCO_17, ImageCoordinateSpace, PoseBatch
from pose_estimation.results.tensors import PoseTensors

_COUNT: int = 5
_K: int = COCO_17.size
_DEVICES: list[torch.device] = [
    torch.device("cpu"),
    *([torch.device("cuda")] if torch.cuda.is_available() else []),
    *([torch.device("mps")] if torch.backends.mps.is_available() else []),
]


def _tensors(device: torch.device = _DEVICES[0], **changes: object) -> PoseTensors:
    generator: torch.Generator = torch.Generator().manual_seed(0)
    values: dict[str, object] = {
        "layout": COCO_17,
        "coordinates": torch.rand(_COUNT, _K, 2, generator=generator).to(device) * 50,
        "scores": torch.rand(_COUNT, _K, generator=generator).to(device),
        "is_valid": (torch.rand(_COUNT, _K, generator=generator) > 0.3).to(device),
        "row_groups": TensorRowGroups(torch.tensor([0, 2, 2, 5], device=device), _COUNT),
        "spaces": ImageCoordinateSpace.of_sizes(np.asarray([(100, 80), (50, 60), (120, 90)], dtype=np.int64)),
        "boxes": Boxes2D(torch.rand(_COUNT, 4, generator=generator).to(device), Box2DFormat.UVWH),
        "person_scores": torch.linspace(0.5, 0.9, _COUNT).to(device),
    }
    values.update(changes)
    return PoseTensors(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize("device", _DEVICES, ids=str)
def test_the_batch_has_the_rows_of_the_tensors(device: torch.device) -> None:
    tensors: PoseTensors = _tensors(device)
    poses: PoseBatch[ImageCoordinateSpace] = tensors.to_batch()
    assert len(tensors) == poses.person_count == _COUNT
    valid: np.ndarray = tensors.is_valid.cpu().numpy()
    np.testing.assert_array_equal(poses.coordinates[valid], tensors.coordinates.cpu().numpy()[valid])
    assert np.isnan(poses.coordinates[~valid]).all()
    assert (poses.scores[~valid] == 0.0).all()
    assert poses.boxes is not None and tensors.boxes is not None
    assert poses.boxes.box_format is Box2DFormat.UVWH
    np.testing.assert_array_equal(poses.boxes.value, tensors.boxes.value.cpu().numpy())
    np.testing.assert_array_equal(poses.row_groups.offsets, [0, 2, 2, 5])
    np.testing.assert_array_equal(tensors.image_indices.cpu().numpy(), poses.image_indices)
    assert poses.spaces is tensors.spaces


def test_the_batch_does_not_follow_later_changes_of_the_tensors() -> None:
    boxes: torch.Tensor = torch.ones(_COUNT, 4, dtype=torch.float64)
    person_scores: torch.Tensor = torch.ones(_COUNT, dtype=torch.float64)
    tensors: PoseTensors = _tensors(boxes=Boxes2D(boxes, Box2DFormat.UVWH), person_scores=person_scores)
    poses: PoseBatch[ImageCoordinateSpace] = tensors.to_batch()
    is_valid: np.ndarray = poses.is_valid.copy()
    for values in (boxes, person_scores, tensors.is_valid):
        values.zero_()
    assert poses.boxes is not None and (poses.boxes.value == 1.0).all()
    assert poses.person_scores is not None and (poses.person_scores == 1.0).all()
    np.testing.assert_array_equal(poses.is_valid, is_valid)


@pytest.mark.parametrize("device", _DEVICES, ids=str)
def test_select_does_what_the_batch_does(device: torch.device) -> None:
    tensors: PoseTensors = _tensors(device)
    rows: list[int] = [1, 4, 2]
    kept: PoseBatch[ImageCoordinateSpace] = tensors.select(torch.tensor(rows, device=device)).to_batch()
    expected: PoseBatch[ImageCoordinateSpace] = tensors.to_batch().select(np.asarray(rows, dtype=np.int64))
    np.testing.assert_array_equal(kept.coordinates, expected.coordinates)
    np.testing.assert_array_equal(kept.scores, expected.scores)
    np.testing.assert_array_equal(kept.is_valid, expected.is_valid)
    np.testing.assert_array_equal(kept.row_groups.offsets, expected.row_groups.offsets)
    assert kept.boxes is not None and expected.boxes is not None
    np.testing.assert_array_equal(kept.boxes.value, expected.boxes.value)
    for dtype in (torch.bool, torch.uint8):
        with pytest.raises(TypeError, match="nonzero"):
            tensors.select(torch.ones(_COUNT, dtype=dtype, device=device))


@pytest.mark.parametrize("row", [-1, _COUNT])
def test_select_refuses_rows_outside_the_batch(row: int) -> None:
    with pytest.raises(IndexError):
        _tensors(torch.device("cpu")).select(torch.tensor([row]))


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"coordinates": torch.zeros(_COUNT, 3, 2)}, ValueError),
        ({"coordinates": torch.zeros(_COUNT, _K, 2, dtype=torch.int64)}, TypeError),
        ({"is_valid": torch.ones(_COUNT, _K)}, TypeError),
        ({"row_groups": TensorRowGroups(torch.tensor([0, 2, 5]), _COUNT)}, ValueError),
        ({"row_groups": TensorRowGroups(torch.tensor([0, 2, 2, 4]), 4)}, ValueError),
        ({"boxes": Boxes2D(torch.zeros(2, 4), Box2DFormat.XYXY)}, ValueError),
        ({"person_scores": torch.zeros(2)}, ValueError),
        ({"person_scores": torch.zeros(_COUNT, device="meta")}, ValueError),
    ],
)
def test_invalid_tensors_are_rejected(changes: dict[str, object], error: type[Exception]) -> None:
    with pytest.raises(error):
        _tensors(**changes)  # type: ignore[arg-type]


@pytest.mark.parametrize("device", _DEVICES, ids=str)
def test_relative_depths_follow_the_rows_to_the_host(device: torch.device) -> None:
    depths: torch.Tensor = torch.rand(_COUNT, _K).to(device)
    tensors: PoseTensors = _tensors(device, relative_depths=depths).select(torch.tensor([3, 4], device=device))
    poses: PoseBatch[ImageCoordinateSpace] = tensors.to_batch()
    assert tensors.has_relative_depths and poses.has_relative_depths and poses[0].has_relative_depths
    assert poses.relative_depths is not None
    expected: np.ndarray = np.where(poses.is_valid, depths[3:].cpu().numpy(), np.nan)
    np.testing.assert_array_equal(poses.relative_depths, expected)
    with pytest.raises(ValueError, match="relative_depths must have shape"):
        _tensors(device, relative_depths=depths[:2])
