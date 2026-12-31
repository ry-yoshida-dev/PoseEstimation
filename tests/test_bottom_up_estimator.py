from collections.abc import Sequence
from typing import override

import numpy as np
import pytest
import torch
from array_type import FloatArray, UInt8Array
from geometry import Box2DFormat
from image_container import ImageBatch, ImageInput
from image_tools import LoadedImages, ResamplingCropper, SamplingLibrary
from inference_engine import Device, ModelRuntime, Precision, RuntimeSettings, TorchDevicePlacement, TorchModelRuntime
from license_kit import UNDECLARED_LICENSE
from model_downloader import WeightsSettings
from PIL import Image

from pose_estimation import COCO_17, ImageCoordinateSpace, PoseBatch
from pose_estimation.models.bottom_up import BottomUpSettings, RtmoParameters, RtmoPoseEstimator
from pose_estimation.models.input_sampler import InputSampler
from pose_estimation.results.tensors import PoseTensors

type ImagePoses = PoseBatch[ImageCoordinateSpace]

_INPUT: int = 160
_SIZES: tuple[tuple[int, int], ...] = ((320, 240), (100, 200), (160, 160))
_DOTS: tuple[tuple[int, int], ...] = ((250, 60), (30, 170), (80, 80))
# One input pixel covers up to 2 image pixels (320 / 160), the coarsest of the three images.
_TOLERANCE: float = 2.0


class BrightestPixelRtmo(torch.nn.Module):
    """
    Stand-in for an RTMO model: one person around the brightest input pixel, and one below the score threshold.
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


def _model(
    module: torch.nn.Module, device: Device = Device.CPU, outputs: tuple[str, ...] = ("dets", "keypoints")
) -> ModelRuntime:
    return TorchModelRuntime(module, TorchDevicePlacement(device, Precision.FLOAT32), ("input",), outputs)


def make_estimator(
    sampler: SamplingLibrary | None = SamplingLibrary.TORCH,
    batch_size: int = 8,
    device: Device = Device.CPU,
    model: torch.nn.Module | None = None,
) -> RtmoPoseEstimator:
    settings: BottomUpSettings = BottomUpSettings(
        weights=WeightsSettings(name="stand-in"),
        input_width=_INPUT,
        input_height=_INPUT,
        sampler=sampler,
        execution=RuntimeSettings(batch_size=batch_size),
    )
    return RtmoPoseEstimator(
        settings=settings,
        model=_model(BrightestPixelRtmo() if model is None else model, device),
        license=UNDECLARED_LICENSE,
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
    estimator: RtmoPoseEstimator = make_estimator(sampler)
    poses: ImagePoses = estimator.estimate_images([Image.fromarray(image) for image in _images()])
    assert not estimator.has_relative_depths and not poses.has_relative_depths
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


def test_chunking_by_batch_size_changes_nothing() -> None:
    images: list[Image.Image] = [Image.fromarray(image) for image in _images()]
    whole: ImagePoses = make_estimator().estimate_images(images)
    chunked: ImagePoses = make_estimator(batch_size=2).estimate_images(images)
    np.testing.assert_allclose(chunked.coordinates, whole.coordinates)
    np.testing.assert_array_equal(chunked.row_groups.offsets, whole.row_groups.offsets)


def test_images_are_loaded_one_batch_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    loads: list[int] = []
    load = ResamplingCropper.load

    def recording(self: ResamplingCropper, images: Sequence[ImageInput], device: torch.device) -> LoadedImages:
        loads.append(len(images))
        return load(self, images, device)

    monkeypatch.setattr(ResamplingCropper, "load", recording)
    images: list[Image.Image] = [Image.fromarray(image) for image in _images()]
    expected: ImagePoses = make_estimator().estimate_images(images)
    assert make_estimator(batch_size=2).estimate_images(images).person_count == 3
    # Large images are loaded one by one, and still share a model call.
    monkeypatch.setattr(InputSampler, "MAX_LOADED_PIXELS", 1)
    np.testing.assert_allclose(make_estimator().estimate_images(images).coordinates, expected.coordinates)
    assert loads == [3, 2, 1, 1, 1, 1]


def test_the_images_loaded_together_stay_within_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    loads: list[int] = []
    load = ResamplingCropper.load

    def recording(self: ResamplingCropper, images: Sequence[ImageInput], device: torch.device) -> LoadedImages:
        loads.append(len(images))
        return load(self, images, device)

    monkeypatch.setattr(ResamplingCropper, "load", recording)
    # Padded to the size of the first image, two images fill the limit exactly.
    monkeypatch.setattr(InputSampler, "MAX_LOADED_PIXELS", 2 * _SIZES[0][0] * _SIZES[0][1])
    make_estimator().estimate_images([Image.fromarray(image) for image in _images()])
    assert loads == [2, 1]


def test_chunks_with_different_row_counts_are_masked_together() -> None:
    images: list[Image.Image] = [Image.fromarray(image) for image in _images()]
    # Chunks of 2 and 1 images return 3 and 2 rows of the same person; every row is kept, none of the padding.
    poses: ImagePoses = make_estimator(batch_size=2, model=ChunkSizedRtmo()).estimate_images(images)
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


class BorderRtmo(torch.nn.Module):
    """
    Stand-in whose first person reaches past every side of the input and whose second one is in its top left corner.
    """

    def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: A002 - ONNX input name
        rows: list[list[float]] = [[-9.0, -9.0, _INPUT + 9.0, _INPUT + 9.0, 0.9], [1.0, 1.0, 9.0, 9.0, 0.8]]
        detections: torch.Tensor = torch.tensor(rows, dtype=input.dtype, device=input.device)
        keypoints: torch.Tensor = torch.full((2, COCO_17.size, 3), -5.0, dtype=input.dtype, device=input.device)
        count: int = input.shape[0]
        return detections.expand(count, -1, -1), keypoints.expand(count, -1, -1, -1)


def test_boxes_are_clipped_to_the_image_and_keypoints_are_not() -> None:
    images: list[Image.Image] = [Image.fromarray(image) for image in _images()]
    poses: ImagePoses = make_estimator(model=BorderRtmo()).estimate_images(images)
    assert poses.boxes is not None
    # The corner of the input shows the border around the first two images, so a person there is not in them.
    np.testing.assert_array_equal(poses.row_groups.counts, [1, 1, 2])
    whole: FloatArray = np.asarray([(0, 0, width, height) for width, height in _SIZES], dtype=np.float64)
    np.testing.assert_allclose(poses.boxes.to_format(Box2DFormat.XYXY)[:3], whole)
    assert (poses.coordinates < 0.0).any(axis=(1, 2)).all()


class CornerPixelRtmo(torch.nn.Module):
    """
    Stand-in with one person over the whole input, whose keypoint scores are the value of the bottom right input pixel.
    """

    def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: A002 - ONNX input name
        detections: torch.Tensor = input.new_tensor([0.0, 0.0, _INPUT, _INPUT, 0.9]).expand(input.shape[0], 1, -1)
        scores: torch.Tensor = input[:, 0, -1, -1][:, None, None, None].expand(-1, 1, COCO_17.size, -1)
        return detections, torch.cat((torch.zeros_like(scores), torch.zeros_like(scores), scores), dim=3)


def _with_parameters(model: torch.nn.Module, parameters: RtmoParameters) -> RtmoPoseEstimator:
    settings: BottomUpSettings = BottomUpSettings(
        weights=WeightsSettings(name="stand-in"), input_width=_INPUT, input_height=_INPUT, parameters=parameters
    )
    return RtmoPoseEstimator(settings=settings, model=_model(model), license=UNDECLARED_LICENSE)


def test_the_border_around_the_scaled_image_has_the_fill_value() -> None:
    estimator: RtmoPoseEstimator = _with_parameters(CornerPixelRtmo(), RtmoParameters(fill_value=37.0))
    poses: ImagePoses = estimator.estimate_images([Image.new("RGB", (320, 80), (200, 200, 200))])
    assert poses.person_count == 1
    np.testing.assert_allclose(poses.scores, 37.0)


def test_a_person_at_the_threshold_is_not_above_it() -> None:
    images: list[Image.Image] = [Image.new("RGB", (_INPUT, _INPUT))]
    # The persons of the stand-in score 0.9 and 0.8.
    estimator: RtmoPoseEstimator = _with_parameters(BorderRtmo(), RtmoParameters(score_threshold=0.8))
    assert estimator.estimate_images(images).person_count == 1


def test_invalid_arguments_are_rejected() -> None:
    with pytest.raises(ValueError, match="at least one image"):
        make_estimator().estimate_images([])
    with pytest.raises(ValueError, match="outputs"):
        RtmoPoseEstimator(
            settings=BottomUpSettings(weights=WeightsSettings(name="stand-in")),
            model=_model(BrightestPixelRtmo(), outputs=("a", "b")),
            license=UNDECLARED_LICENSE,
        )
