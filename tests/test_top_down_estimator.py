import numpy as np
import pytest
import torch
from array_type import FloatArray, IndexArray, UInt8Array
from geometry import Box2dConverter, Box2DFormat, Boxes2D
from inference_engine import Device, Precision, TorchGraphRuntime, TorchRuntime
from PIL import Image

from pose_estimation import (
    COCO_17,
    CropPlacement,
    CropSettings,
    HeatmapRefinement,
    InputAlignment,
    KeypointLayout,
    SamplingLibrary,
)
from pose_estimation.images import PixelNormalization
from pose_estimation.models.top_down import TopDownPoseEstimator
from pose_estimation.models.top_down.keypoint_decoder import KeypointDecoder
from pose_estimation.models.top_down.methods.rtmpose.keypoint_decoder import SimccKeypointDecoder
from pose_estimation.models.top_down.methods.vitpose.keypoint_decoder import HeatmapKeypointDecoder
from pose_estimation.poses import PackedPoseBatch
from pose_estimation.tensors import PoseTensors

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
    Stand-in for an RTMPose graph: every keypoint's SimCC vectors peak at the brightest column and row of the crop.
    """

    def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: A002 - ONNX input name
        gray: torch.Tensor = input.mean(dim=1)
        columns: torch.Tensor = gray.amax(dim=1).repeat_interleave(2, dim=-1)
        rows: torch.Tensor = gray.amax(dim=2).repeat_interleave(2, dim=-1)
        count: int = COCO_17.size
        return columns[:, None].expand(-1, count, -1), rows[:, None].expand(-1, count, -1)


class BrightestPixelHeatmaps(torch.nn.Module):
    """
    Stand-in for a ViTPose graph: heatmaps peak at the brightest pixel.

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


def make_estimator(
    sampler: SamplingLibrary = SamplingLibrary.TORCH,
    is_flip_test: bool = False,
    max_batch_size: int = 64,
    is_heatmap: bool = False,
    device: Device = Device.CPU,
    layout: KeypointLayout = COCO_17,
) -> TopDownPoseEstimator:
    module: torch.nn.Module = BrightestPixelHeatmaps() if is_heatmap else BrightestPixelSimcc()
    names: tuple[tuple[str, ...], tuple[str, ...]] = (
        (("pixel_values",), ("heatmaps",)) if is_heatmap else (("input",), ("simcc_x", "simcc_y"))
    )
    decoder: KeypointDecoder = (
        HeatmapKeypointDecoder(refinement=HeatmapRefinement.NONE)
        if is_heatmap
        else SimccKeypointDecoder(input_width=_WIDTH, input_height=_HEIGHT)
    )
    return TopDownPoseEstimator(
        graph=TorchGraphRuntime(module, TorchRuntime(device, Precision.FLOAT32), *names),
        decoder=decoder,
        layout=layout,
        input_width=_WIDTH,
        input_height=_HEIGHT,
        normalization=PixelNormalization(),
        cropping=CropSettings(
            padding=1.0,
            alignment=InputAlignment.UNBIASED if is_heatmap else InputAlignment.STANDARD,
            sampler=sampler,
        ),
        is_flip_test=is_flip_test,
        max_batch_size=max_batch_size,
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


_OFFSETS: IndexArray = np.asarray([0, 2, 3], dtype=np.intp)
_SCORES: FloatArray = np.asarray([0.9, 0.8, 0.7])


def _present(values: FloatArray | None) -> FloatArray:
    assert values is not None
    return values


def _assert_same(first: PackedPoseBatch, second: PackedPoseBatch, atol: float = 1e-4) -> None:
    np.testing.assert_allclose(first.coordinates, second.coordinates, atol=atol)
    np.testing.assert_allclose(first.scores, second.scores, atol=atol)
    np.testing.assert_array_equal(first.is_valid, second.is_valid)
    np.testing.assert_array_equal(first.offsets, second.offsets)


def _pil(images: list[UInt8Array]) -> list[Image.Image]:
    return [Image.fromarray(image) for image in images]


@pytest.mark.parametrize("sampler", list(SamplingLibrary))
def test_keypoints_land_on_the_dots_in_image_pixels(sampler: SamplingLibrary) -> None:
    poses: PackedPoseBatch = make_estimator(sampler).estimate_boxes(
        _pil(_images()), Boxes2D.register(_boxes(), Box2DFormat.XYXY), offsets=_OFFSETS, box_scores=_SCORES
    )
    assert poses.image_count == 2
    np.testing.assert_array_equal(poses.offsets, _OFFSETS)
    np.testing.assert_array_equal(poses.person_counts, [2, 1])
    assert poses.is_valid.all()
    np.testing.assert_allclose(poses.coordinates, np.broadcast_to(_dots()[:, None], poses.coordinates.shape), atol=0.5)
    np.testing.assert_allclose(_present(poses.boxes_in(Box2DFormat.XYXY)), _boxes())
    np.testing.assert_allclose(_present(poses.person_scores), _SCORES)
    np.testing.assert_allclose(poses.image_sizes, _SIZES)


def test_box_formats_give_the_same_poses() -> None:
    estimator: TopDownPoseEstimator = make_estimator()
    reference: PackedPoseBatch = estimator.estimate_boxes(
        _pil(_images()), Boxes2D.register(_boxes(), Box2DFormat.XYXY), offsets=_OFFSETS
    )
    for box_format in (Box2DFormat.XYWH, Box2DFormat.UVWH):
        values: FloatArray = np.asarray(Box2dConverter.convert(_boxes(), Box2DFormat.XYXY, box_format))
        poses: PackedPoseBatch = estimator.estimate_boxes(
            _pil(_images()), Boxes2D.register(values, box_format), offsets=_OFFSETS
        )
        _assert_same(poses, reference)
        np.testing.assert_allclose(_present(poses.boxes_in(Box2DFormat.XYXY)), _boxes(), atol=1e-9)


def test_host_and_device_samplers_agree() -> None:
    images: list[Image.Image] = _pil(_images())
    boxes: Boxes2D = Boxes2D.register(_boxes() + 0.3, Box2DFormat.XYXY)
    opencv: PackedPoseBatch = make_estimator(SamplingLibrary.OPENCV).estimate_boxes(images, boxes, offsets=_OFFSETS)
    torch_poses: PackedPoseBatch = make_estimator(SamplingLibrary.TORCH).estimate_boxes(images, boxes, offsets=_OFFSETS)
    _assert_same(opencv, torch_poses, atol=0.51)


@pytest.mark.parametrize("runtime_device", _devices(), ids=str)
def test_tensor_path_equals_the_numpy_path(runtime_device: Device) -> None:
    estimator: TopDownPoseEstimator = make_estimator(device=runtime_device)
    device: torch.device = estimator.device
    expected: PackedPoseBatch = estimator.estimate_boxes(
        _pil(_images()), Boxes2D.register(_boxes(), Box2DFormat.XYXY), offsets=_OFFSETS, box_scores=_SCORES
    )
    tensors: PoseTensors = estimator.estimate_box_tensors(
        [torch.from_numpy(image).permute(2, 0, 1).to(device) for image in _images()],
        torch.from_numpy(_boxes()),
        Box2DFormat.XYXY,
        torch.from_numpy(_OFFSETS.astype(np.int64)),
        box_scores=torch.from_numpy(_SCORES),
    )
    assert tensors.coordinates.device.type == device.type
    np.testing.assert_array_equal(tensors.image_indices.cpu().numpy(), [0, 0, 1])
    _assert_same(tensors.to_packed(), expected)


def test_flip_test_of_a_mirror_symmetric_model_changes_nothing() -> None:
    images: list[Image.Image] = _pil(_images())
    boxes: Boxes2D = Boxes2D.register(_boxes(), Box2DFormat.XYXY)
    plain: PackedPoseBatch = make_estimator().estimate_boxes(images, boxes, offsets=_OFFSETS)
    flipped: PackedPoseBatch = make_estimator(is_flip_test=True).estimate_boxes(images, boxes, offsets=_OFFSETS)
    _assert_same(flipped, plain)


@pytest.mark.parametrize("is_flip_test", [False, True])
def test_chunking_by_max_batch_size_changes_nothing(is_flip_test: bool) -> None:
    images: list[Image.Image] = _pil(_images())
    boxes: Boxes2D = Boxes2D.register(_boxes(), Box2DFormat.XYXY)
    whole: PackedPoseBatch = make_estimator(is_flip_test=is_flip_test).estimate_boxes(images, boxes, offsets=_OFFSETS)
    smallest: int = 2 if is_flip_test else 1
    chunked: PackedPoseBatch = make_estimator(is_flip_test=is_flip_test, max_batch_size=smallest).estimate_boxes(
        images, boxes, offsets=_OFFSETS
    )
    _assert_same(chunked, whole)


def test_heatmap_models_land_within_one_heatmap_cell() -> None:
    poses: PackedPoseBatch = make_estimator(is_heatmap=True).estimate_boxes(
        _pil(_images()), Boxes2D.register(_boxes(), Box2DFormat.XYXY), offsets=_OFFSETS
    )
    np.testing.assert_allclose(poses.coordinates, np.broadcast_to(_dots()[:, None], poses.coordinates.shape), atol=4.0)


def test_crops_give_crop_pixels_or_image_pixels_with_a_placement() -> None:
    images: list[UInt8Array] = _images()
    crops: list[UInt8Array] = [
        images[image][y1 : y1 + _HEIGHT, x1 : x1 + _WIDTH].copy() for image, x1, y1, _, _ in _PERSONS
    ]
    estimator: TopDownPoseEstimator = make_estimator()
    local: PackedPoseBatch = estimator.estimate_crops(_pil(crops))
    corners: FloatArray = _boxes()[:, :2]
    assert local.image_count == 3
    np.testing.assert_allclose(
        local.coordinates, np.broadcast_to((_dots() - corners)[:, None], local.coordinates.shape), atol=0.5
    )
    placement: CropPlacement = CropPlacement.from_slices(
        Boxes2D.register(_boxes(), Box2DFormat.XYXY),
        np.full((3, 2), (_WIDTH, _HEIGHT), dtype=np.float64),
        np.asarray([0, 0, 1], dtype=np.intp),
        np.asarray(_SIZES, dtype=np.float64),
    )
    placed: PackedPoseBatch = estimator.estimate_crops(_pil(crops), placement)
    np.testing.assert_array_equal(placed.offsets, _OFFSETS)
    np.testing.assert_allclose(
        placed.coordinates, np.broadcast_to(_dots()[:, None], placed.coordinates.shape), atol=0.5
    )
    np.testing.assert_allclose(_present(placed.boxes_in(Box2DFormat.XYXY)), _boxes(), atol=1e-6)
    tensors: PoseTensors = estimator.estimate_crop_tensors(
        [torch.from_numpy(crop).permute(2, 0, 1) for crop in crops], placement
    )
    _assert_same(tensors.to_packed(), placed)


def test_placed_boxes_cover_the_scaled_slices_edge_to_edge() -> None:
    crops: list[UInt8Array] = [crop[:_HEIGHT, :_WIDTH] for crop in _images()[:1]]
    # The crop was resized by a factor 2 from the box, so its edges 0 and W map to x1 and x1 + 2 W.
    scaled: FloatArray = np.asarray([[30.0, 50.0, 30.0 + 2 * _WIDTH, 50.0 + 2 * _HEIGHT]])
    placement: CropPlacement = CropPlacement.from_slices(
        Boxes2D.register(scaled, Box2DFormat.XYXY),
        np.asarray([[_WIDTH, _HEIGHT]], dtype=np.float64),
        np.asarray([0], dtype=np.intp),
        np.asarray([_SIZES[0]], dtype=np.float64),
    )
    placed: PackedPoseBatch = make_estimator().estimate_crops(_pil(crops), placement)
    np.testing.assert_allclose(_present(placed.boxes_in(Box2DFormat.XYXY)), scaled, atol=1e-6)


def test_images_without_boxes_give_empty_images() -> None:
    poses: PackedPoseBatch = make_estimator().estimate_boxes(
        _pil(_images()), Boxes2D.register(np.zeros((0, 4)), Box2DFormat.XYXY), offsets=np.zeros(3, dtype=np.intp)
    )
    assert len(poses) == 0
    assert poses.image_count == 2
    assert poses.coordinates.shape == (0, COCO_17.size, 2)


def test_invalid_arguments_are_rejected() -> None:
    estimator: TopDownPoseEstimator = make_estimator()
    images: list[Image.Image] = _pil(_images())
    boxes: Boxes2D = Boxes2D.register(_boxes(), Box2DFormat.XYXY)
    with pytest.raises(ValueError, match="offsets"):
        estimator.estimate_boxes(images, boxes)
    with pytest.raises(ValueError, match="offsets"):
        estimator.estimate_boxes(images, boxes, offsets=np.asarray([0, 3, 2], dtype=np.intp))
    with pytest.raises(ValueError, match="offsets"):
        estimator.estimate_box_tensors(
            [torch.zeros(3, 10, 10, dtype=torch.uint8)],
            torch.from_numpy(_boxes()),
            Box2DFormat.XYXY,
            torch.tensor([0, 2, 3]),
        )
    with pytest.raises(ValueError, match="outputs"):
        TopDownPoseEstimator(
            graph=TorchGraphRuntime(
                BrightestPixelSimcc(), TorchRuntime(Device.CPU, Precision.FLOAT32), ("input",), ("a", "b")
            ),
            decoder=SimccKeypointDecoder(input_width=_WIDTH, input_height=_HEIGHT),
            layout=COCO_17,
            input_width=_WIDTH,
            input_height=_HEIGHT,
            normalization=PixelNormalization(),
            cropping=CropSettings(),
        )
    with pytest.raises(ValueError, match="max_batch_size"):
        make_estimator(is_flip_test=True, max_batch_size=1)
