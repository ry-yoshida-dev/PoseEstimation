from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import cast

import numpy as np
import pytest
import torch
from array_type import FloatArray, IndexArray, UInt8Array
from array_utility import RowGroups
from geometry import Box2DFormat, Boxes2D
from image_container import ImageBatch, ImageInput
from image_tools import LoadedImages, ResamplingCropper, SamplingLibrary
from inference_engine import (
    Device,
    ModelRuntime,
    Precision,
    RuntimeSettings,
    TensorRowGroups,
    TorchDevicePlacement,
    TorchModelRuntime,
)
from license_kit import UNDECLARED_LICENSE
from model_downloader import WeightsSettings
from PIL import Image

from pose_estimation import (
    COCO_17,
    CropPlacement,
    CropSettings,
    ImageCoordinateSpace,
    PoseBatch,
    RtmPoseParameters,
    StandardLayout,
    TopDownBackend,
    TopDownPoseEstimator,
    TopDownSettings,
    VitPoseParameters,
)
from pose_estimation.models.input_sampler import InputSampler
from pose_estimation.models.top_down.backends.keypoint_decoder import KeypointDecoder
from pose_estimation.models.top_down.backends.rtmpose.keypoint_decoder import RtmPoseKeypointDecoder
from pose_estimation.models.top_down.backends.vitpose.keypoint_decoder import VitPoseKeypointDecoder
from pose_estimation.results.tensors import PoseTensors

type ImagePoses = PoseBatch[ImageCoordinateSpace]

# Crops are 96x128 and boxes 96x128 with no padding, so crop pixels are image pixels shifted by the box corner.
_WIDTH: int = 96
_HEIGHT: int = 128
_SIZES: tuple[tuple[int, int], ...] = ((320, 240), (200, 300))
# (image, x1, y1, dot x, dot y): the dot is the brightest pixel inside each box.
_PERSONS: tuple[tuple[int, int, int, int, int], ...] = (
    (0, 10, 20, 40, 70),
    (0, 180, 90, 230, 150),
    (1, 50, 100, 77, 133),
)


class BrightestPixelSimcc(torch.nn.Module):
    """
    Stand-in for an RTMPose model: every keypoint's SimCC vectors peak at the brightest column and row of the crop.
    """

    def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: A002 - ONNX input name
        gray: torch.Tensor = input.mean(dim=1)
        columns: torch.Tensor = gray.amax(dim=1).repeat_interleave(2, dim=-1)
        rows: torch.Tensor = gray.amax(dim=2).repeat_interleave(2, dim=-1)
        count: int = COCO_17.size
        return columns[:, None].expand(-1, count, -1), rows[:, None].expand(-1, count, -1)


class BrightestPixelHeatmaps(torch.nn.Module):
    """
    Stand-in for a ViTPose model: heatmaps peak at the brightest pixel.

    Every keypoint's heatmap is the crop brightness pooled to a quarter of its size and shifted to a zero minimum.
    """

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        pooled: torch.Tensor = torch.nn.functional.avg_pool2d(pixel_values.mean(dim=1, keepdim=True), 4)
        # Heatmaps are positive at their peaks; keypoints whose maximum is not are not found.
        shifted: torch.Tensor = pooled - pooled.amin(dim=(2, 3), keepdim=True)
        return shifted.expand(-1, COCO_17.size, -1, -1)


def _devices() -> list[Device]:
    # Accelerators are tested where present; MPS also covers the float32 coordinates of devices without float64.
    return [
        Device.CPU,
        *([Device.CUDA] if torch.cuda.is_available() else []),
        *([Device.MPS] if torch.backends.mps.is_available() else []),
    ]


def _settings(
    batch_size: int = 64,
    is_flip_test: bool = False,
    sampler: SamplingLibrary | None = SamplingLibrary.TORCH,
    body_parts: tuple[str, ...] = (),
) -> TopDownSettings:
    return TopDownSettings(
        backend=TopDownBackend.RTMPOSE,
        weights=WeightsSettings(name="stand-in"),
        layout=StandardLayout.COCO_17,
        body_parts=body_parts,
        input_width=_WIDTH,
        input_height=_HEIGHT,
        cropping=CropSettings(padding=1.0, sampler=sampler),
        is_flip_test=is_flip_test,
        execution=RuntimeSettings(batch_size=batch_size),
    )


def _rtmpose_decoder() -> RtmPoseKeypointDecoder:
    return RtmPoseKeypointDecoder(_WIDTH, _HEIGHT, RtmPoseParameters())


def make_estimator(
    sampler: SamplingLibrary | None = SamplingLibrary.TORCH,
    is_flip_test: bool = False,
    batch_size: int = 64,
    is_heatmap: bool = False,
    device: Device = Device.CPU,
    body_parts: tuple[str, ...] = (),
) -> TopDownPoseEstimator:
    module: torch.nn.Module = BrightestPixelHeatmaps() if is_heatmap else BrightestPixelSimcc()
    names: tuple[tuple[str, ...], tuple[str, ...]] = (
        (("pixel_values",), ("heatmaps",)) if is_heatmap else (("input",), ("simcc_x", "simcc_y"))
    )
    decoder: KeypointDecoder = (
        VitPoseKeypointDecoder(VitPoseParameters(dark_kernel_size=None)) if is_heatmap else _rtmpose_decoder()
    )
    settings: TopDownSettings = _settings(batch_size, is_flip_test, sampler, body_parts)
    placement: TorchDevicePlacement = TorchDevicePlacement(device, Precision.FLOAT32)
    return TopDownPoseEstimator(
        settings=settings,
        model=TorchModelRuntime(module, placement, *names),
        decoder=decoder,
        license=UNDECLARED_LICENSE,
    )


def _images() -> list[UInt8Array]:
    images: list[UInt8Array] = [np.zeros((height, width, 3), dtype=np.uint8) for width, height in _SIZES]
    for image, _, _, x, y in _PERSONS:
        images[image][y, x] = 255
    return images


def _boxes() -> FloatArray:
    return np.asarray([(x1, y1, x1 + _WIDTH, y1 + _HEIGHT) for _, x1, y1, _, _ in _PERSONS], dtype=np.float64)


def _dots() -> FloatArray:
    return np.asarray([(x, y) for _, _, _, x, y in _PERSONS], dtype=np.float64)


_ROWS: RowGroups = RowGroups.from_counts(np.asarray([2, 1], dtype=np.int64))
_SCORES: FloatArray = np.asarray([0.9, 0.8, 0.7])


def _present(values: FloatArray | None) -> FloatArray:
    assert values is not None
    return values


def _corners(poses: ImagePoses) -> FloatArray:
    assert poses.boxes is not None
    return poses.boxes.to_format(Box2DFormat.XYXY)


def _batch(images: list[UInt8Array], device: torch.device) -> ImageBatch:
    return ImageBatch.from_tensors([torch.from_numpy(image).permute(2, 0, 1) for image in images], device=device)


def _assert_same(first: ImagePoses, second: ImagePoses, atol: float = 1e-4) -> None:
    np.testing.assert_allclose(first.coordinates, second.coordinates, atol=atol)
    np.testing.assert_allclose(first.scores, second.scores, atol=atol)
    np.testing.assert_array_equal(first.is_valid, second.is_valid)
    np.testing.assert_array_equal(first.row_groups.offsets, second.row_groups.offsets)


def _pil(images: list[UInt8Array]) -> list[Image.Image]:
    return [Image.fromarray(image) for image in images]


@pytest.mark.parametrize("sampler", list(SamplingLibrary))
def test_keypoints_land_on_the_dots_in_image_pixels(sampler: SamplingLibrary) -> None:
    poses: ImagePoses = make_estimator(sampler).estimate_boxes(
        _pil(_images()), Boxes2D(_boxes(), Box2DFormat.XYXY), row_groups=_ROWS, box_scores=_SCORES
    )
    assert len(poses) == 2
    np.testing.assert_array_equal(poses.row_groups.counts, [2, 1])
    assert poses.is_valid.all()
    np.testing.assert_allclose(poses.coordinates, np.broadcast_to(_dots()[:, None], poses.coordinates.shape), atol=0.5)
    np.testing.assert_allclose(_corners(poses), _boxes())
    np.testing.assert_allclose(_present(poses.person_scores), _SCORES)
    assert [(space.width, space.height) for space in poses.spaces] == list(_SIZES)


def test_box_formats_give_the_same_poses() -> None:
    estimator: TopDownPoseEstimator = make_estimator()
    reference: ImagePoses = estimator.estimate_boxes(
        _pil(_images()), Boxes2D(_boxes(), Box2DFormat.XYXY), row_groups=_ROWS
    )
    assert not estimator.has_relative_depths and not reference.has_relative_depths
    for box_format in (Box2DFormat.XYWH, Box2DFormat.UVWH):
        boxes: Boxes2D[FloatArray] = Boxes2D(_boxes(), Box2DFormat.XYXY).with_format(box_format)
        poses: ImagePoses = estimator.estimate_boxes(_pil(_images()), boxes, row_groups=_ROWS)
        _assert_same(poses, reference)
        assert poses.boxes is not None and poses.boxes.box_format is box_format
        np.testing.assert_allclose(_corners(poses), _boxes(), atol=1e-9)


def test_a_model_on_the_cpu_crops_with_opencv_by_default() -> None:
    images: list[Image.Image] = _pil(_images())
    boxes: Boxes2D[FloatArray] = Boxes2D(_boxes() + 0.3, Box2DFormat.XYXY)
    default: ImagePoses = make_estimator(None).estimate_boxes(images, boxes, row_groups=_ROWS)
    opencv: ImagePoses = make_estimator(SamplingLibrary.OPENCV).estimate_boxes(images, boxes, row_groups=_ROWS)
    _assert_same(default, opencv, atol=0.0)


def test_host_and_device_samplers_agree() -> None:
    images: list[Image.Image] = _pil(_images())
    boxes: Boxes2D[FloatArray] = Boxes2D(_boxes() + 0.3, Box2DFormat.XYXY)
    opencv: ImagePoses = make_estimator(SamplingLibrary.OPENCV).estimate_boxes(images, boxes, row_groups=_ROWS)
    torch_poses: ImagePoses = make_estimator(SamplingLibrary.TORCH).estimate_boxes(images, boxes, row_groups=_ROWS)
    _assert_same(opencv, torch_poses, atol=0.51)


@pytest.mark.parametrize("runtime_device", _devices(), ids=str)
def test_tensor_path_equals_the_numpy_path(runtime_device: Device) -> None:
    estimator: TopDownPoseEstimator = make_estimator(device=runtime_device)
    device: torch.device = estimator.device
    expected: ImagePoses = estimator.estimate_boxes(
        _pil(_images()), Boxes2D(_boxes(), Box2DFormat.XYXY), row_groups=_ROWS, box_scores=_SCORES
    )
    tensors: PoseTensors = estimator.estimate_box_tensors(
        _batch(_images(), device),
        Boxes2D(torch.from_numpy(_boxes()), Box2DFormat.XYXY),
        TensorRowGroups.from_row_groups(_ROWS, device),
        box_scores=torch.from_numpy(_SCORES),
    )
    assert tensors.coordinates.device.type == device.type
    np.testing.assert_array_equal(tensors.image_indices.cpu().numpy(), [0, 0, 1])
    _assert_same(tensors.to_batch(), expected)


def test_flip_test_of_a_mirror_symmetric_model_changes_nothing() -> None:
    images: list[Image.Image] = _pil(_images())
    boxes: Boxes2D[FloatArray] = Boxes2D(_boxes(), Box2DFormat.XYXY)
    plain: ImagePoses = make_estimator().estimate_boxes(images, boxes, row_groups=_ROWS)
    flipped: ImagePoses = make_estimator(is_flip_test=True).estimate_boxes(images, boxes, row_groups=_ROWS)
    _assert_same(flipped, plain)


@pytest.mark.parametrize("is_flip_test", [False, True])
def test_chunking_by_batch_size_changes_nothing(is_flip_test: bool) -> None:
    images: list[Image.Image] = _pil(_images())
    boxes: Boxes2D[FloatArray] = Boxes2D(_boxes(), Box2DFormat.XYXY)
    whole: ImagePoses = make_estimator(is_flip_test=is_flip_test).estimate_boxes(images, boxes, row_groups=_ROWS)
    smallest: int = 2 if is_flip_test else 1
    chunked: ImagePoses = make_estimator(is_flip_test=is_flip_test, batch_size=smallest).estimate_boxes(
        images, boxes, row_groups=_ROWS
    )
    _assert_same(chunked, whole)


@pytest.mark.parametrize("is_flip_test", [False, True])
def test_images_are_loaded_with_the_batches_that_show_them(is_flip_test: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    loads: list[int] = []
    load = ResamplingCropper.load

    def recording(self: ResamplingCropper, images: Sequence[ImageInput], device: torch.device) -> LoadedImages:
        loads.append(len(images))
        return load(self, images, device)

    monkeypatch.setattr(ResamplingCropper, "load", recording)
    images: list[Image.Image] = _pil([_images()[0]] * 7)
    # Images 0 to 6 hold 5, 0, 1, 1, 0, 1 and 1 persons.
    row_groups: RowGroups = RowGroups.from_counts(np.asarray([5, 0, 1, 1, 0, 1, 1], dtype=np.int64))
    boxes: FloatArray = np.repeat(_boxes()[:1], 9, axis=0)
    poses: ImagePoses = make_estimator(batch_size=4 if is_flip_test else 2, is_flip_test=is_flip_test).estimate_boxes(
        images, Boxes2D(boxes, Box2DFormat.XYXY), row_groups
    )
    # Batches of 2 persons show the images 00, 00, 02, 35, 6: image 0 is loaded once for the first two.
    assert loads == [1, 2, 2, 1]
    np.testing.assert_allclose(poses.coordinates, np.full_like(poses.coordinates, 1.0) * _dots()[0], atol=0.5)


@pytest.mark.parametrize("sampler", list(SamplingLibrary))
def test_loading_fewer_images_at_once_changes_nothing(
    sampler: SamplingLibrary, monkeypatch: pytest.MonkeyPatch
) -> None:
    images: list[Image.Image] = _pil([*_images(), *_images()])
    boxes: Boxes2D[FloatArray] = Boxes2D(np.concatenate([_boxes(), _boxes()]), Box2DFormat.XYXY)
    row_groups: RowGroups = RowGroups.from_counts(np.asarray([2, 1, 2, 1], dtype=np.int64))
    together: ImagePoses = make_estimator(sampler).estimate_boxes(images, boxes, row_groups)
    monkeypatch.setattr(InputSampler, "MAX_LOADED_PIXELS", 1)
    _assert_same(make_estimator(sampler).estimate_boxes(images, boxes, row_groups), together)
    np.testing.assert_allclose(together.coordinates[3:], together.coordinates[:3])


def test_a_model_of_another_keypoint_format_is_refused() -> None:
    estimator: TopDownPoseEstimator = make_estimator(body_parts=("right_arm",))
    # The right arm is 2, 3 and 4 there, which are eyes and ears of the COCO-17 stand-in.
    openpose: TopDownSettings = replace(estimator.settings, layout=StandardLayout.OPENPOSE_BODY_25)
    with pytest.raises(ValueError, match="keypoints of openpose"):
        TopDownPoseEstimator(
            settings=openpose, model=estimator.model, decoder=estimator.decoder, license=UNDECLARED_LICENSE
        ).estimate_boxes(_pil(_images()), Boxes2D(_boxes(), Box2DFormat.XYXY), _ROWS)


def test_heatmap_models_land_within_one_heatmap_cell() -> None:
    poses: ImagePoses = make_estimator(is_heatmap=True).estimate_boxes(
        _pil(_images()), Boxes2D(_boxes(), Box2DFormat.XYXY), row_groups=_ROWS
    )
    np.testing.assert_allclose(poses.coordinates, np.broadcast_to(_dots()[:, None], poses.coordinates.shape), atol=4.0)


def test_crops_give_crop_pixels_or_image_pixels_with_a_placement() -> None:
    images: list[UInt8Array] = _images()
    crops: list[UInt8Array] = [
        images[image][y1 : y1 + _HEIGHT, x1 : x1 + _WIDTH].copy() for image, x1, y1, _, _ in _PERSONS
    ]
    estimator: TopDownPoseEstimator = make_estimator()
    local: ImagePoses = estimator.estimate_crops(_pil(crops))
    corners: FloatArray = _boxes()[:, :2]
    assert len(local) == 3
    np.testing.assert_allclose(
        local.coordinates, np.broadcast_to((_dots() - corners)[:, None], local.coordinates.shape), atol=0.5
    )
    placement: CropPlacement = CropPlacement.from_slices(
        Boxes2D(_boxes(), Box2DFormat.XYXY),
        np.full((3, 2), (_WIDTH, _HEIGHT), dtype=np.float64),
        _ROWS,
        np.asarray(_SIZES, dtype=np.float64),
    )
    placed: ImagePoses = estimator.estimate_crops(_pil(crops), placement)
    np.testing.assert_array_equal(placed.row_groups.offsets, _ROWS.offsets)
    np.testing.assert_allclose(
        placed.coordinates, np.broadcast_to(_dots()[:, None], placed.coordinates.shape), atol=0.5
    )
    np.testing.assert_allclose(_corners(placed), _boxes(), atol=1e-6)
    tensors: PoseTensors = estimator.estimate_crop_tensors(_batch(crops, estimator.device), placement)
    _assert_same(tensors.to_batch(), placed)


def test_placed_boxes_cover_the_scaled_slices_edge_to_edge() -> None:
    crops: list[UInt8Array] = [crop[:_HEIGHT, :_WIDTH] for crop in _images()[:1]]
    # The crop was resized by a factor 2 from the box, so its edges 0 and W map to x1 and x1 + 2 W.
    scaled: FloatArray = np.asarray([[30.0, 50.0, 30.0 + 2 * _WIDTH, 50.0 + 2 * _HEIGHT]])
    placement: CropPlacement = CropPlacement.from_slices(
        Boxes2D(scaled, Box2DFormat.XYXY),
        np.asarray([[_WIDTH, _HEIGHT]], dtype=np.float64),
        RowGroups.from_counts(np.asarray([1], dtype=np.int64)),
        np.asarray([_SIZES[0]], dtype=np.float64),
    )
    placed: ImagePoses = make_estimator().estimate_crops(_pil(crops), placement)
    np.testing.assert_allclose(_corners(placed), scaled, atol=1e-6)


def test_images_without_boxes_give_empty_images() -> None:
    poses: ImagePoses = make_estimator().estimate_boxes(
        _pil(_images()),
        Boxes2D(np.zeros((0, 4)), Box2DFormat.XYXY),
        row_groups=RowGroups.from_counts(np.zeros(2, dtype=np.int64)),
    )
    assert len(poses) == 2
    assert poses.person_count == 0
    assert poses.coordinates.shape == (0, COCO_17.size, 2)


def test_invalid_arguments_are_rejected() -> None:
    estimator: TopDownPoseEstimator = make_estimator()
    images: list[Image.Image] = _pil(_images())
    boxes: Boxes2D[FloatArray] = Boxes2D(_boxes(), Box2DFormat.XYXY)
    with pytest.raises(ValueError, match="row_groups"):
        estimator.estimate_boxes(images, boxes)
    with pytest.raises(ValueError, match="row_groups"):
        estimator.estimate_boxes(images, boxes, row_groups=RowGroups.from_counts(np.asarray([3], dtype=np.int64)))
    with pytest.raises(ValueError, match="row_groups"):
        estimator.estimate_box_tensors(
            _batch(_images(), estimator.device),
            Boxes2D(torch.from_numpy(_boxes()), Box2DFormat.XYXY),
            TensorRowGroups(torch.tensor([0, 1, 2]), 2),
        )
    with pytest.raises(ValueError, match="box_scores"):
        estimator.estimate_boxes(images, boxes, row_groups=_ROWS, box_scores=_SCORES[:2])
    with pytest.raises(ValueError, match="finite"):
        estimator.estimate_boxes(images, boxes, row_groups=_ROWS, box_scores=np.asarray([0.5, np.inf, 0.5]))
    with pytest.raises(ValueError, match="image 1 has more than 8 bits"):
        depth: Image.Image = Image.fromarray(np.zeros((300, 200), dtype=np.uint16))
        estimator.estimate_boxes([images[0], depth], boxes, row_groups=_ROWS)
    with pytest.raises(ValueError, match="at least one"):
        estimator.estimate_boxes([], boxes, row_groups=_ROWS)
    with pytest.raises(ValueError, match="outputs"):
        TopDownPoseEstimator(
            settings=_settings(),
            model=TorchModelRuntime(
                BrightestPixelSimcc(), TorchDevicePlacement(Device.CPU, Precision.FLOAT32), ("input",), ("a", "b")
            ),
            decoder=_rtmpose_decoder(),
            license=UNDECLARED_LICENSE,
        )
    with pytest.raises(ValueError, match="batch_size"):
        make_estimator(is_flip_test=True, batch_size=1)


@pytest.mark.parametrize("runtime_device", _devices(), ids=str)
@pytest.mark.parametrize("sampler", list(SamplingLibrary))
def test_every_box_keeps_its_row_also_without_a_visible_part(sampler: SamplingLibrary, runtime_device: Device) -> None:
    person: FloatArray = _boxes()[0]
    boxes: FloatArray = np.asarray(
        [
            [5.0, 5.0, 5.0, 60.0],  # no width
            person,
            [60.0, 60.0, 20.0, 20.0],  # inverted
            [np.nan, 0.0, 10.0, 10.0],
            [0.0, 0.0, np.inf, 10.0],
            [-90.0, -90.0, -10.0, -10.0],  # above and left of the image
            person,
            [320.0, 0.0, 400.0, 100.0],  # starts at the right edge
        ]
    )
    is_visible: list[bool] = [False, True, False, False, False, False, True, False]
    estimator: TopDownPoseEstimator = make_estimator(sampler, batch_size=3, device=runtime_device)
    poses: ImagePoses = estimator.estimate_boxes(
        _pil(_images())[:1], Boxes2D(boxes, Box2DFormat.XYXY), box_scores=np.linspace(0.1, 0.8, len(boxes))
    )
    assert poses.person_count == len(boxes)
    np.testing.assert_array_equal(poses.is_valid.all(axis=1), is_visible)
    np.testing.assert_array_equal(poses.is_valid.any(axis=1), is_visible)
    assert np.isnan(poses.coordinates[~np.asarray(is_visible)]).all()
    assert (poses.scores[~np.asarray(is_visible)] == 0.0).all()
    np.testing.assert_allclose(_corners(poses), boxes)
    np.testing.assert_allclose(_present(poses.person_scores), np.linspace(0.1, 0.8, len(boxes)))
    # The persons next to invisible boxes get the poses they have alone.
    alone: ImagePoses = estimator.estimate_boxes(_pil(_images())[:1], Boxes2D(person[None], Box2DFormat.XYXY))
    np.testing.assert_array_equal(poses.coordinates[1], alone.coordinates[0])
    np.testing.assert_array_equal(poses.coordinates[6], alone.coordinates[0])


def test_box_rows_follow_other_arrays_through_a_selection() -> None:
    poses: ImagePoses = make_estimator().estimate_boxes(
        _pil(_images()), Boxes2D(_boxes(), Box2DFormat.XYXY), row_groups=_ROWS, box_scores=_SCORES
    )
    embeddings: FloatArray = np.arange(6.0).reshape(3, 2)
    rows: IndexArray = np.flatnonzero(_present(poses.person_scores) < 0.85)
    kept: ImagePoses = poses.select(rows)
    np.testing.assert_array_equal(embeddings[rows], embeddings[1:])
    np.testing.assert_allclose(_corners(kept), _boxes()[rows])
    np.testing.assert_array_equal(kept.row_groups.counts, [1, 1])


class SyncFreeModel:
    """
    Model whose tensors hold no values, so any step that makes the host read one fails.
    """

    input_names: tuple[str, ...] = ("input",)
    output_names: tuple[str, ...] = ("simcc_x", "simcc_y")
    tensor_device: torch.device = torch.device("meta")

    def run_tensors(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        count: int = inputs["input"].shape[0]
        return {
            "simcc_x": torch.empty((count, COCO_17.size, 2 * _WIDTH), device="meta"),
            "simcc_y": torch.empty((count, COCO_17.size, 2 * _HEIGHT), device="meta"),
        }


def test_the_tensor_path_never_reads_a_value_of_the_device() -> None:
    meta: torch.device = torch.device("meta")
    estimator: TopDownPoseEstimator = TopDownPoseEstimator(
        settings=_settings(batch_size=4, is_flip_test=True),
        model=cast(ModelRuntime, SyncFreeModel()),
        decoder=_rtmpose_decoder(),
        license=UNDECLARED_LICENSE,
    )
    poses: PoseTensors = estimator.estimate_box_tensors(
        ImageBatch.from_tensor(torch.empty((2, 3, 240, 320), dtype=torch.uint8, device=meta)),
        Boxes2D(torch.empty((3, 4), device=meta), Box2DFormat.XYWH),
        TensorRowGroups(torch.empty(3, dtype=torch.int64, device=meta), 3),
        torch.empty(3, device=meta),
    )
    kept: PoseTensors = poses.select(torch.empty(2, dtype=torch.int64, device=meta))
    assert tuple(kept.coordinates.shape) == (2, COCO_17.size, 2)
    with pytest.raises((NotImplementedError, RuntimeError)):
        poses.to_batch()


def test_tensor_results_do_not_follow_later_changes_of_the_input() -> None:
    estimator: TopDownPoseEstimator = make_estimator()
    boxes: torch.Tensor = torch.from_numpy(_boxes()).requires_grad_()
    scores: torch.Tensor = torch.tensor(_SCORES, dtype=torch.float64)
    poses: PoseTensors = estimator.estimate_box_tensors(
        _batch(_images(), estimator.device),
        Boxes2D(boxes, Box2DFormat.XYXY),
        TensorRowGroups.from_row_groups(_ROWS, estimator.device),
        scores,
    )
    with torch.no_grad():
        boxes += 50.0
        scores.zero_()
    assert poses.boxes is not None and poses.person_scores is not None
    np.testing.assert_array_equal(poses.boxes.value.numpy(), _boxes())
    np.testing.assert_array_equal(poses.person_scores.numpy(), _SCORES)
    assert not poses.coordinates.requires_grad


def test_bare_arrays_are_refused_as_images() -> None:
    arrays: Sequence[ImageInput] = cast(Sequence[ImageInput], _images())
    with pytest.raises(TypeError, match="image 0 must be a PIL image or an image container"):
        make_estimator().estimate_crops(arrays)


@pytest.mark.parametrize("value", [0.0, float("inf"), float("nan")])
def test_factors_must_be_positive_and_finite(value: float) -> None:
    with pytest.raises(ValueError, match="padding"):
        CropSettings(padding=value)
    with pytest.raises(ValueError, match="simcc_split_ratio"):
        RtmPoseParameters(simcc_split_ratio=value)
    with pytest.raises(ValueError, match="crop_sizes"):
        CropPlacement.from_slices(
            Boxes2D(np.asarray([[0.0, 0.0, 10.0, 10.0]]), Box2DFormat.XYXY),
            np.asarray([[value, 5.0]]),
            RowGroups.from_counts(np.asarray([1], dtype=np.int64)),
            np.asarray([[320.0, 240.0]]),
        )
