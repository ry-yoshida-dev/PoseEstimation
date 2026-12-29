import importlib
from types import ModuleType

import cv2
import numpy as np
import pytest
import torch
from array_type import FloatArray, UInt8Array
from array_utility import RowGroups
from data_scaler import FixedStandardizer
from geometry.planar import Box2DFormat, Boxes2D
from image_container import ChannelOrder, ImageBatch
from image_tools import CropAlignment, CropRegions, ImageSize, LoadedImages, ResamplingCropper, SamplingLibrary
from PIL import Image

from pose_estimation import CropPlacement
from pose_estimation.models.input_sampler import InputSampler

# Vendored verbatim from mmpose 759b39c and rtmlib 5ea82df (tests/reference); loaded as modules so that the untyped
# reference code stays out of the type checkers.
MMPOSE: ModuleType = importlib.import_module("reference.mmpose_post_processing")
RTMLIB: ModuleType = importlib.import_module("reference.rtmlib_post_processing")

INPUT_WIDTH: int = 48
INPUT_HEIGHT: int = 64
INPUT_SIZE: ImageSize = ImageSize(width=INPUT_WIDTH, height=INPUT_HEIGHT)


def person_boxes() -> FloatArray:
    """
    XYXY boxes: tall, wide, tiny, sub-pixel, and reaching past the image borders.
    """
    return np.asarray(
        [
            [10.0, 12.0, 40.0, 90.0],
            [5.5, 20.25, 95.0, 50.75],
            [60.0, 60.0, 63.0, 61.0],
            [-15.0, -8.0, 30.0, 70.0],
            [70.0, 40.0, 140.0, 130.0],
        ],
        dtype=np.float64,
    )


def grouped(*counts: int) -> RowGroups:
    return RowGroups.from_counts(np.asarray(counts, dtype=np.int64))


def box_tensors() -> Boxes2D[torch.Tensor]:
    return Boxes2D(torch.from_numpy(person_boxes()), Box2DFormat.XYXY)


def mmpose_regions(boxes: FloatArray, padding: float = 1.25) -> tuple[FloatArray, FloatArray]:
    """
    Compute regions as mmpose's ``GetBBoxCenterScale(padding=1.25)`` followed by ``TopdownAffine._fix_aspect_ratio``.
    """
    regions: tuple[FloatArray, FloatArray] = MMPOSE.bbox_xyxy2cs(boxes.copy(), padding=padding)
    fixed: FloatArray = MMPOSE._fix_aspect_ratio(regions[1], aspect_ratio=INPUT_WIDTH / INPUT_HEIGHT)
    return np.asarray(regions[0], dtype=np.float64), np.asarray(fixed, dtype=np.float64)


def smooth_images() -> list[UInt8Array]:
    """
    Make smooth 8-bit RGB images of three sizes.

    OpenCV quantizes source positions to 1/32 pixel, which moves a smooth image by far less than one gray level.
    """
    images: list[UInt8Array] = []
    for index, (height, width) in enumerate(((90, 120), (200, 64), (150, 150))):
        ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
        channels: list[FloatArray] = [
            127.5 + 100.0 * np.sin(xs / (9.0 + channel + index)) * np.cos(ys / (13.0 - channel)) for channel in range(3)
        ]
        images.append(np.clip(np.stack(channels, axis=-1), 0, 255).round().astype(np.uint8))
    return images


@pytest.mark.parametrize("box_format", list(Box2DFormat))
def test_regions_of_any_box_format_match_mmpose(box_format: Box2DFormat) -> None:
    regions: CropRegions = CropRegions.from_boxes(box_tensors().with_format(box_format), INPUT_SIZE, 1.25)
    center, scale = mmpose_regions(person_boxes())
    # Formats with aspect ratios or areas round-trip through divisions and square roots.
    np.testing.assert_allclose(regions.center.numpy(), center, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(regions.scale.numpy(), scale, rtol=1e-9, atol=1e-9)


def test_regions_match_the_rtmlib_preprocessing() -> None:
    center, scale = RTMLIB.bbox_xyxy2cs(person_boxes(), padding=1.25)
    regions: CropRegions = CropRegions.from_boxes(box_tensors(), INPUT_SIZE, 1.25)
    image: UInt8Array = np.zeros((10, 10, 3), dtype=np.uint8)
    for row in range(len(regions)):
        # rtmlib fixes the aspect ratio of each instance's (2,) scale inside top_down_affine.
        _, fixed = RTMLIB.top_down_affine((INPUT_WIDTH, INPUT_HEIGHT), scale[row], center[row], image)
        np.testing.assert_allclose(regions.scale[row].numpy(), np.asarray(fixed).ravel(), rtol=1e-9)


@pytest.mark.parametrize("alignment", list(CropAlignment))
def test_warps_match_mmpose(alignment: CropAlignment) -> None:
    regions: CropRegions = CropRegions.from_boxes(box_tensors(), INPUT_SIZE, 1.25)
    to_input: FloatArray = regions.image_to_crop(INPUT_SIZE, alignment).numpy()
    for row in range(len(regions)):
        center: FloatArray = regions.center[row].numpy()
        scale: FloatArray = regions.scale[row].numpy()
        match alignment:
            case CropAlignment.STANDARD:
                expected: FloatArray = MMPOSE.get_warp_matrix(
                    center, scale, 0.0, output_size=(INPUT_WIDTH, INPUT_HEIGHT)
                )
            case CropAlignment.UNBIASED:
                expected = MMPOSE.get_udp_warp_matrix(center, scale, 0.0, output_size=(INPUT_WIDTH, INPUT_HEIGHT))
        # mmpose builds the matrices in float32 (cv2.getAffineTransform of float32 points, or a float32 array), so
        # they agree to float32 precision of translations of up to ~100 pixels.
        np.testing.assert_allclose(to_input[row], expected, rtol=1e-5, atol=1e-4)


def channel_inputs(
    library: SamplingLibrary,
    model_order: ChannelOrder,
    normalization: FixedStandardizer | None,
    images: LoadedImages,
) -> list[float]:
    """Sample the center of single-colored images, one value per channel."""
    sampler: InputSampler = InputSampler(
        cropper=ResamplingCropper(size=ImageSize(width=4, height=4), library=library),
        channel_order=model_order,
        normalization=normalization,
    )
    regions: CropRegions = CropRegions(center=torch.tensor([[8.0, 8.0]]), scale=torch.tensor([[4.0, 4.0]]))
    inputs: torch.Tensor = sampler.sample(images, regions, torch.tensor([0]), torch.device("cpu"))
    assert inputs.dtype == torch.float32 and inputs.shape == (1, 3, 4, 4)
    return [float(channel[2, 2]) for channel in inputs[0]]


@pytest.mark.parametrize("library", list(SamplingLibrary))
def test_channels_are_ordered_before_they_are_normalized(library: SamplingLibrary) -> None:
    rgb: UInt8Array = np.full((16, 16, 3), (10, 20, 30), dtype=np.uint8)
    loaded: LoadedImages = (
        [rgb] if library is SamplingLibrary.OPENCV else ImageBatch.from_inputs([Image.fromarray(rgb)])
    )
    statistics: FixedStandardizer = FixedStandardizer(mean=(1.0, 2.0, 3.0), standard_deviation=(2.0, 4.0, 8.0))
    assert channel_inputs(library, ChannelOrder.RGB, None, loaded) == [10.0, 20.0, 30.0]
    assert channel_inputs(library, ChannelOrder.BGR, None, loaded) == [30.0, 20.0, 10.0]
    assert channel_inputs(library, ChannelOrder.BGR, statistics, loaded) == [14.5, 4.5, 0.875]


def test_channels_of_bgr_images_are_not_reversed_twice() -> None:
    bgr: ImageBatch = ImageBatch.from_tensors(
        [torch.tensor([30, 20, 10], dtype=torch.uint8)[:, None, None].expand(3, 16, 16)], channel_order=ChannelOrder.BGR
    )
    assert channel_inputs(SamplingLibrary.TORCH, ChannelOrder.BGR, None, bgr) == [30.0, 20.0, 10.0]
    assert channel_inputs(SamplingLibrary.TORCH, ChannelOrder.RGB, None, bgr) == [10.0, 20.0, 30.0]


def test_only_rgb_and_bgr_are_channel_orders_of_a_model() -> None:
    with pytest.raises(ValueError, match="rgb or bgr"):
        InputSampler.check_channel_order(ChannelOrder.HSV)


@pytest.mark.parametrize(
    ("chosen", "device", "expected"),
    [
        (None, "cpu", SamplingLibrary.OPENCV),
        (None, "cuda", SamplingLibrary.TORCH),
        (None, "mps", SamplingLibrary.TORCH),
        (SamplingLibrary.TORCH, "cpu", SamplingLibrary.TORCH),
        (SamplingLibrary.OPENCV, "cuda", SamplingLibrary.OPENCV),
    ],
)
def test_the_device_chooses_the_sampler_unless_the_settings_do(
    chosen: SamplingLibrary | None, device: str, expected: SamplingLibrary
) -> None:
    assert InputSampler.sampling_library(chosen, torch.device(device)) is expected


def test_crop_placement_maps_sliced_and_resized_crops() -> None:
    regions: Boxes2D[FloatArray] = Boxes2D(
        np.asarray([[10.0, 20.0, 74.0, 148.0], [0.0, 0.0, 64.0, 128.0], [5.0, 7.0, 25.0, 17.0]]), Box2DFormat.XYXY
    )
    placement: CropPlacement = CropPlacement.from_slices(
        regions,
        np.asarray([[64.0, 128.0], [32.0, 64.0], [40.0, 10.0]]),
        grouped(1, 2),
        np.asarray([[200.0, 200.0], [100.0, 100.0]]),
    )
    # An unresized crop maps pixel u to x1 + u; a crop resized by f maps it to x1 + (u + 0.5) f - 0.5, the center of
    # the image block it averages (OpenCV's and Pillow's half-pixel-center resizing).
    np.testing.assert_allclose(placement.crop_to_image[0], [[1.0, 0.0, 10.0], [0.0, 1.0, 20.0]])
    np.testing.assert_allclose(placement.crop_to_image[1], [[2.0, 0.0, 0.5], [0.0, 2.0, 0.5]])
    np.testing.assert_allclose(placement.crop_to_image[2], [[0.5, 0.0, 4.75], [0.0, 1.0, 7.0]])
    assert len(placement) == 3
    assert not placement.crop_to_image.flags.writeable


def test_crop_placement_agrees_with_cv2_resize() -> None:
    image: UInt8Array = smooth_images()[0]
    crop: UInt8Array = np.asarray(
        cv2.resize(image[10:50, 20:100], (40, 20), interpolation=cv2.INTER_AREA), dtype=np.uint8
    )
    placement: CropPlacement = CropPlacement.from_slices(
        Boxes2D(np.asarray([[20.0, 10.0, 100.0, 50.0]]), Box2DFormat.XYXY),
        np.asarray([[40.0, 20.0]]),
        grouped(1),
        np.asarray([[120.0, 90.0]]),
    )
    # Halving averages 2 x 2 blocks; the map sends each crop pixel to its block's center.
    u, v = 7, 3
    x, y = placement.crop_to_image[0] @ np.asarray([u, v, 1.0])
    block: FloatArray = image[int(y - 0.5) : int(y + 1.5), int(x - 0.5) : int(x + 1.5)].astype(np.float64)
    assert block.shape[:2] == (2, 2)
    np.testing.assert_allclose(crop[v, u], block.mean(axis=(0, 1)), atol=1.0)


def test_crop_placement_accepts_any_box_format() -> None:
    xyxy: FloatArray = np.asarray([[10.0, 20.0, 74.0, 148.0], [3.0, 4.0, 9.0, 12.0]])
    sizes: FloatArray = np.asarray([[32.0, 64.0], [6.0, 8.0]])
    expected: CropPlacement = CropPlacement.from_slices(
        Boxes2D(xyxy, Box2DFormat.XYXY),
        sizes,
        grouped(2),
        np.asarray([[200.0, 200.0]]),
    )
    xywh: FloatArray = np.concatenate((xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]), axis=1)
    placement: CropPlacement = CropPlacement.from_slices(
        Boxes2D(xywh, Box2DFormat.XYWH),
        sizes,
        grouped(2),
        np.asarray([[200.0, 200.0]]),
    )
    np.testing.assert_allclose(placement.crop_to_image, expected.crop_to_image)


def test_crop_placement_rejects_invalid_values() -> None:
    regions: Boxes2D[FloatArray] = Boxes2D(np.asarray([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 5.0, 5.0]]), Box2DFormat.XYXY)
    sizes: FloatArray = np.asarray([[10.0, 10.0], [5.0, 5.0]])
    image_sizes: FloatArray = np.asarray([[20.0, 20.0], [20.0, 20.0]])
    with pytest.raises(ValueError, match="crop_sizes"):
        CropPlacement.from_slices(regions, sizes[:1], grouped(1, 1), image_sizes)
    with pytest.raises(ValueError, match="crop_sizes"):
        CropPlacement.from_slices(
            regions,
            np.asarray([[10.0, 0.0], [5.0, 5.0]]),
            grouped(1, 1),
            image_sizes,
        )
    for corners in ([50.0, 10.0, 20.0, 60.0], [50.0, 10.0, 50.0, 60.0], [np.nan, 0.0, 5.0, 5.0]):
        # An inverted region would mirror the keypoints, an empty one put them all on a line.
        broken: Boxes2D[FloatArray] = Boxes2D(np.asarray([[0.0, 0.0, 10.0, 10.0], corners]), Box2DFormat.XYXY)
        with pytest.raises(ValueError, match=r"regions .* rows \[1\]"):
            CropPlacement.from_slices(broken, sizes, grouped(1, 1), image_sizes)
    for counts in ([1, 2], [1, 1, 0]):
        with pytest.raises(ValueError, match="row_groups"):
            CropPlacement.from_slices(regions, sizes, grouped(*counts), image_sizes)
    for width in (0.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="image_sizes"):
            CropPlacement.from_slices(regions, sizes, grouped(1, 1), np.asarray([[20.0, width], [20.0, 20.0]]))
    with pytest.raises(ValueError, match="finite"):
        CropPlacement(
            crop_to_image=np.full((1, 2, 3), np.nan),
            row_groups=grouped(1),
            image_sizes=np.asarray([[1.0, 1.0]]),
        )
