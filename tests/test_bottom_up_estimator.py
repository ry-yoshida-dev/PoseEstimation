from typing import override

import numpy as np
import pytest
import torch
from array_type import FloatArray, UInt8Array
from geometry import Box2DFormat
from image_container import ChannelOrder, ImageBatch
from inference_engine import Device, Precision, TorchGraphRuntime, TorchRuntime
from PIL import Image

from pose_estimation import COCO_17, ImageCoordinateSpace, PoseBatch
from pose_estimation.input_sampling import PixelNormalization, SamplingLibrary
from pose_estimation.models.bottom_up import RtmoParameters, RtmoPoseEstimator
from pose_estimation.result.tensor import PoseTensors

type ImagePoses = PoseBatch[ImageCoordinateSpace]

_INPUT: int = 160
_SIZES: tuple[tuple[int, int], ...] = ((320, 240), (100, 200), (160, 160))
_DOTS: tuple[tuple[int, int], ...] = ((250, 60), (30, 170), (80, 80))
# One input pixel covers up to 2 image pixels (320 / 160), the coarsest of the three images.
_TOLERANCE: float = 2.0


class BrightestPixelRtmo(torch.nn.Module):
    """
    Stand-in for an RTMO graph: one person around the brightest input pixel, and one below the score threshold.
    """

    def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: A002 - ONNX input name
        gray: torch.Tensor = input.mean(dim=1).flatten(1)
        flat: torch.Tensor = gray.argmax(dim=1)
        x: torch.Tensor = (flat % input.shape[3]).to(input.dtype)
        y: torch.Tensor = torch.div(flat, input.shape[3], rounding_mode="floor").to(input.dtype)
        kept: torch.Tensor = torch.stack((x - 10, y - 10, x + 10, y + 10, torch.full_like(x, 0.9)), dim=1)
        dropped: torch.Tensor = torch.tensor(
            [0.0, 0.0, 5.0, 5.0, 0.05], dtype=input.dtype, device=input.device
        ).expand_as(kept)
        detections: torch.Tensor = torch.stack((kept, dropped), dim=1)
        point: torch.Tensor = torch.stack((x, y, torch.ones_like(x)), dim=1)
        keypoints: torch.Tensor = point[:, None, None].expand(-1, 2, COCO_17.size, -1)
        return detections, keypoints


class ChunkSizedRtmo(BrightestPixelRtmo):
    """
    Stand-in whose row count grows with the chunk, so that chunks of different sizes return different row counts.
    """

    @override
    def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: A002 - ONNX input name
        detections, keypoints = super().forward(input)
        rows: int = input.shape[0] + 1
        return detections[:, :1].expand(-1, rows, -1).clone(), keypoints[:, :1].expand(-1, rows, -1, -1).clone()


def _devices() -> list[Device]:
    return [
        Device.CPU,
        *([Device.CUDA] if torch.cuda.is_available() else []),
        *([Device.MPS] if torch.backends.mps.is_available() else []),
    ]


def make_estimator(
    sampler: SamplingLibrary = SamplingLibrary.TORCH,
    max_batch_size: int = 8,
    device: Device = Device.CPU,
    model: torch.nn.Module | None = None,
) -> RtmoPoseEstimator:
    return RtmoPoseEstimator(
        graph=TorchGraphRuntime(
            BrightestPixelRtmo() if model is None else model,
            TorchRuntime(device, Precision.FLOAT32),
            ("input",),
            ("dets", "keypoints"),
        ),
        layout=COCO_17,
        input_width=_INPUT,
        input_height=_INPUT,
        normalization=PixelNormalization(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0), channel_order=ChannelOrder.BGR),
        nms_score_threshold=RtmoParameters().nms_score_threshold,
        sampler=sampler,
        max_batch_size=max_batch_size,
    )


def _images() -> list[UInt8Array]:
    images: list[UInt8Array] = [np.zeros((height, width, 3), dtype=np.uint8) for width, height in _SIZES]
    for image, (x, y) in zip(images, _DOTS, strict=True):
        image[y - 1 : y + 2, x - 1 : x + 2] = 255
    return images


def _expected() -> FloatArray:
    return np.broadcast_to(np.asarray(_DOTS, dtype=np.float64)[:, None], (len(_DOTS), COCO_17.size, 2))


@pytest.mark.parametrize("sampler", list(SamplingLibrary))
def test_persons_above_the_threshold_are_kept_in_image_pixels(sampler: SamplingLibrary) -> None:
    poses: ImagePoses = make_estimator(sampler).estimate_images([Image.fromarray(image) for image in _images()])
    np.testing.assert_array_equal(poses.row_groups.offsets, [0, 1, 2, 3])
    np.testing.assert_allclose(poses.coordinates, _expected(), atol=_TOLERANCE)
    assert poses.person_scores is not None
    np.testing.assert_allclose(poses.person_scores, np.full(3, 0.9), rtol=1e-6)
    assert poses.boxes is not None
    boxes: FloatArray = poses.boxes.to_format(Box2DFormat.XYXY)
    dots: FloatArray = np.asarray(_DOTS, dtype=np.float64)
    assert (boxes[:, :2] < dots).all()
    assert (boxes[:, 2:] > dots).all()
    assert [(space.width, space.height) for space in poses.spaces] == list(_SIZES)


def test_chunking_by_max_batch_size_changes_nothing() -> None:
    images: list[Image.Image] = [Image.fromarray(image) for image in _images()]
    whole: ImagePoses = make_estimator().estimate_images(images)
    chunked: ImagePoses = make_estimator(max_batch_size=2).estimate_images(images)
    np.testing.assert_allclose(chunked.coordinates, whole.coordinates)
    np.testing.assert_array_equal(chunked.row_groups.offsets, whole.row_groups.offsets)


def test_chunks_with_different_row_counts_are_masked_together() -> None:
    images: list[Image.Image] = [Image.fromarray(image) for image in _images()]
    # Chunks of 2 and 1 images return 3 and 2 rows of the same person; every row is kept, none of the padding.
    poses: ImagePoses = make_estimator(max_batch_size=2, model=ChunkSizedRtmo()).estimate_images(images)
    np.testing.assert_array_equal(poses.row_groups.offsets, [0, 3, 6, 8])
    expected: FloatArray = np.repeat(_expected(), [3, 3, 2], axis=0)
    np.testing.assert_allclose(poses.coordinates, expected, atol=_TOLERANCE)


@pytest.mark.parametrize("runtime_device", _devices(), ids=str)
def test_tensor_path_equals_the_numpy_path(runtime_device: Device) -> None:
    estimator: RtmoPoseEstimator = make_estimator(device=runtime_device)
    expected: ImagePoses = estimator.estimate_images([Image.fromarray(image) for image in _images()])
    tensors: PoseTensors = estimator.estimate_image_tensors(
        ImageBatch.from_tensors(
            [torch.from_numpy(image).permute(2, 0, 1) for image in _images()], device=estimator.device
        )
    )
    assert tensors.coordinates.device.type == estimator.device.type
    packed: ImagePoses = tensors.to_batch()
    np.testing.assert_allclose(packed.coordinates, expected.coordinates, atol=1e-4)
    np.testing.assert_array_equal(packed.row_groups.offsets, expected.row_groups.offsets)


def test_boxes_scores_and_poses_share_their_rows() -> None:
    poses: ImagePoses = make_estimator().estimate_images([Image.fromarray(image) for image in _images()])
    assert poses.boxes is not None and poses.person_scores is not None
    assert len(poses.boxes) == len(poses.person_scores) == poses.person_count == 3
    # Every box is centered on the keypoints of its row, and stays so after a selection.
    centers: FloatArray = poses.boxes.center
    np.testing.assert_allclose(poses.coordinates[:, 0], centers, atol=1e-6)
    kept: ImagePoses = poses.select(np.asarray([0, 2], dtype=np.int64))
    assert kept.boxes is not None
    np.testing.assert_allclose(kept.coordinates[:, 0], kept.boxes.center, atol=1e-6)
    np.testing.assert_array_equal(kept.row_groups.counts, [1, 0, 1])


def test_invalid_arguments_are_rejected() -> None:
    with pytest.raises(ValueError, match="at least one image"):
        make_estimator().estimate_images([])
    with pytest.raises(ValueError, match="nms"):
        RtmoPoseEstimator(
            graph=TorchGraphRuntime(
                BrightestPixelRtmo(), TorchRuntime(Device.CPU, Precision.FLOAT32), ("input",), ("dets", "keypoints")
            ),
            layout=COCO_17,
            input_width=_INPUT,
            input_height=_INPUT,
            normalization=PixelNormalization(),
            score_threshold=0.01,
            nms_score_threshold=0.05,
        )
    with pytest.raises(ValueError, match="outputs"):
        RtmoPoseEstimator(
            graph=TorchGraphRuntime(
                BrightestPixelRtmo(), TorchRuntime(Device.CPU, Precision.FLOAT32), ("input",), ("a", "b")
            ),
            layout=COCO_17,
            input_width=_INPUT,
            input_height=_INPUT,
            normalization=PixelNormalization(),
            nms_score_threshold=0.05,
        )
