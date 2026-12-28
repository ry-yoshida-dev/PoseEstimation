import importlib
from collections.abc import Callable
from types import ModuleType

import cv2
import numpy as np
import pytest
import torch
from array_type import BoolArray, FloatArray

from pose_estimation import RtmPoseParameters, RtmPoseScoreRule, VitPoseParameters
from pose_estimation.models.top_down.backends.rtmpose.keypoint_decoder import RtmPoseKeypointDecoder
from pose_estimation.models.top_down.backends.vitpose.dark_refiner import VitPoseDarkRefiner
from pose_estimation.models.top_down.backends.vitpose.keypoint_decoder import VitPoseKeypointDecoder
from pose_estimation.models.top_down.crop_keypoints import CropKeypoints

# Vendored verbatim from mmpose 759b39c and rtmlib 5ea82df (tests/reference); loaded as modules so
# that the untyped reference code stays out of the type checkers.
MMPOSE: ModuleType = importlib.import_module("reference.mmpose_post_processing")
RTMLIB: ModuleType = importlib.import_module("reference.rtmlib_post_processing")

type Maximum = Callable[[FloatArray, FloatArray], tuple[FloatArray, FloatArray]]
type Refine = Callable[[FloatArray, FloatArray, int], FloatArray]

FLIP_INDICES: list[int] = [0, 2, 1, 4, 3]
INPUT_WIDTH: int = 192
INPUT_HEIGHT: int = 256
DEVICES: list[object] = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")),
]


def simcc_outputs(seed: int = 0) -> tuple[FloatArray, FloatArray]:
    """
    SimCC vectors of 3 crops and 5 keypoints at split ratio 2; keypoint 3 of crop 1 has no positive bin on either axis.
    """
    generator: np.random.Generator = np.random.default_rng(seed)
    simcc_x: FloatArray = generator.normal(size=(3, 5, INPUT_WIDTH * 2)).astype(np.float32)
    simcc_y: FloatArray = generator.normal(size=(3, 5, INPUT_HEIGHT * 2)).astype(np.float32)
    simcc_x[1, 3] = -np.abs(simcc_x[1, 3]) - 0.1
    simcc_y[1, 3] = -np.abs(simcc_y[1, 3]) - 0.1
    return simcc_x, simcc_y


def gaussian_heatmaps(seed: int = 0, height: int = 64, width: int = 48) -> tuple[FloatArray, FloatArray]:
    """
    Heatmaps of 3 crops and 5 keypoints: noisy Gaussians of sigma 2 at sub-pixel centers, as UDP-trained models emit.

    Keypoint 2 of crop 0 is negative everywhere, so it has no maximum.
    """
    generator: np.random.Generator = np.random.default_rng(seed)
    centers: FloatArray = generator.uniform((3.0, 3.0), (width - 4.0, height - 4.0), size=(3, 5, 2))
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    distances: FloatArray = (xs - centers[..., 0, None, None]) ** 2 + (ys - centers[..., 1, None, None]) ** 2
    heatmaps: FloatArray = np.exp(-distances / (2.0 * 2.0**2)) * generator.uniform(0.3, 1.0, size=(3, 5, 1, 1))
    heatmaps = (heatmaps + generator.normal(scale=0.01, size=heatmaps.shape)).astype(np.float32)
    heatmaps[0, 2] = -np.abs(heatmaps[0, 2]) - 0.01
    return heatmaps, centers


def decode_simcc(decoder: RtmPoseKeypointDecoder, simcc_x: FloatArray, simcc_y: FloatArray) -> CropKeypoints:
    return decoder.decode({"simcc_x": torch.from_numpy(simcc_x), "simcc_y": torch.from_numpy(simcc_y)})


def decode_heatmaps(decoder: VitPoseKeypointDecoder, heatmaps: FloatArray, device: str = "cpu") -> CropKeypoints:
    return decoder.decode({"heatmaps": torch.from_numpy(heatmaps).to(device)})


def heatmap_pixels(keypoints: CropKeypoints, height: int, width: int) -> FloatArray:
    """
    Convert decoded fractions back to heatmap pixels, as the references return them.
    """
    fractions: FloatArray = keypoints.fractions.cpu().double().numpy()
    return fractions * np.asarray((width - 1, height - 1), dtype=np.float64)


@pytest.mark.parametrize(
    ("rule", "reference"),
    [(RtmPoseScoreRule.MINIMUM, "mmpose"), (RtmPoseScoreRule.MEAN, "rtmlib")],
)
def test_simcc_matches_the_reference_maxima(rule: RtmPoseScoreRule, reference: str) -> None:
    # mmpose's get_simcc_maximum scores by the smaller peak, rtmlib's by the mean of both peaks.
    simcc_x, simcc_y = simcc_outputs()
    maximum: Maximum = MMPOSE.get_simcc_maximum if reference == "mmpose" else RTMLIB.get_simcc_maximum
    locations, values = maximum(simcc_x.copy(), simcc_y.copy())
    keypoints: CropKeypoints = decode_simcc(
        RtmPoseKeypointDecoder(INPUT_WIDTH, INPUT_HEIGHT, RtmPoseParameters(simcc_score_rule=rule)), simcc_x, simcc_y
    )
    is_valid: BoolArray = values > 0.0
    np.testing.assert_array_equal(keypoints.is_valid.numpy(), is_valid)
    np.testing.assert_allclose(keypoints.scores.numpy(), values, rtol=1e-6, atol=1e-7)
    # mmpose decodes a bin as bin / split_ratio input pixels; the decoder returns that as a fraction of the input.
    expected: FloatArray = locations / 2.0 / np.asarray((INPUT_WIDTH, INPUT_HEIGHT), dtype=np.float32)
    np.testing.assert_allclose(keypoints.fractions.numpy()[is_valid], expected[is_valid], rtol=0.0, atol=1e-7)
    assert not bool(keypoints.is_valid[1, 3])


def test_simcc_split_ratio_scales_the_bins() -> None:
    simcc_x: FloatArray = np.zeros((1, 1, 3 * 64), dtype=np.float32)
    simcc_y: FloatArray = np.zeros((1, 1, 3 * 32), dtype=np.float32)
    simcc_x[0, 0, 96] = 1.0
    simcc_y[0, 0, 24] = 0.5
    keypoints: CropKeypoints = decode_simcc(
        RtmPoseKeypointDecoder(64, 32, RtmPoseParameters(simcc_split_ratio=3.0)), simcc_x, simcc_y
    )
    # Bin 96 at 3 bins per pixel is input pixel 32 of 64; bin 24 is pixel 8 of 32.
    np.testing.assert_allclose(keypoints.fractions.numpy(), [[[0.5, 0.25]]])
    np.testing.assert_allclose(keypoints.scores.numpy(), [[0.5]])


def test_simcc_unflip_matches_flip_vectors() -> None:
    simcc_x, simcc_y = simcc_outputs(1)
    flipped_x, flipped_y = simcc_outputs(2)
    decoder: RtmPoseKeypointDecoder = RtmPoseKeypointDecoder(INPUT_WIDTH, INPUT_HEIGHT, RtmPoseParameters())
    expected_x, expected_y = MMPOSE.flip_vectors(torch.from_numpy(flipped_x), torch.from_numpy(flipped_y), FLIP_INDICES)
    averaged: dict[str, torch.Tensor] = decoder.average_flipped(
        {"simcc_x": torch.from_numpy(simcc_x), "simcc_y": torch.from_numpy(simcc_y)},
        {"simcc_x": torch.from_numpy(flipped_x), "simcc_y": torch.from_numpy(flipped_y)},
        torch.tensor(FLIP_INDICES),
    )
    # mmpose's RTMCCHead.predict averages (outputs + flip_vectors(flipped)) * 0.5.
    torch.testing.assert_close(averaged["simcc_x"], (torch.from_numpy(simcc_x) + expected_x) * 0.5)
    torch.testing.assert_close(averaged["simcc_y"], (torch.from_numpy(simcc_y) + expected_y) * 0.5)


def test_simcc_rejects_bad_settings_and_outputs() -> None:
    with pytest.raises(ValueError, match="positive"):
        RtmPoseParameters(simcc_split_ratio=0.0)
    decoder: RtmPoseKeypointDecoder = RtmPoseKeypointDecoder(INPUT_WIDTH, INPUT_HEIGHT, RtmPoseParameters())
    with pytest.raises(ValueError, match="shapes"):
        decoder.decode({"simcc_x": torch.zeros(2, 5, 10), "simcc_y": torch.zeros(2, 4, 10)})
    # Bins of a 384 x 288 model with the settings of a 256 x 192 one would all be scaled by 1.5.
    with pytest.raises(ValueError, match="576 column and 768 row bins"):
        decoder.decode({"simcc_x": torch.zeros(2, 5, 2 * 288), "simcc_y": torch.zeros(2, 5, 2 * 384)})


def test_heatmap_unflip_matches_flip_heatmaps() -> None:
    heatmaps, _ = gaussian_heatmaps(3)
    decoder: VitPoseKeypointDecoder = VitPoseKeypointDecoder(VitPoseParameters())
    unflipped: torch.Tensor = decoder.unflip({"heatmaps": torch.from_numpy(heatmaps)}, torch.tensor(FLIP_INDICES))[
        "heatmaps"
    ]
    expected: torch.Tensor = MMPOSE.flip_heatmaps(
        torch.from_numpy(heatmaps.copy()), flip_indices=FLIP_INDICES, flip_mode="heatmap", shift_heatmap=False
    )
    torch.testing.assert_close(unflipped, expected)


def test_no_refinement_takes_the_integer_maxima() -> None:
    heatmaps, _ = gaussian_heatmaps()
    locations, values = MMPOSE.get_heatmap_maximum(heatmaps.copy())
    keypoints: CropKeypoints = decode_heatmaps(
        VitPoseKeypointDecoder(VitPoseParameters(dark_kernel_size=None)), heatmaps
    )
    is_valid: BoolArray = values > 0.0
    np.testing.assert_array_equal(keypoints.is_valid.numpy(), is_valid)
    np.testing.assert_allclose(keypoints.scores.numpy(), values, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(heatmap_pixels(keypoints, 64, 48)[is_valid], locations[is_valid], atol=1e-5)
    assert not bool(keypoints.is_valid[0, 2])


def reference_dark(heatmaps: FloatArray, kernel_size: int) -> FloatArray:
    """
    Decode with mmpose 0.x's ``post_dark_udp`` as rtmlib and the ViTPose repository run it, on the whole batch.
    """
    locations, _ = MMPOSE.get_heatmap_maximum(heatmaps.copy())
    refine: Refine = RTMLIB.post_dark_udp
    return refine(locations.copy(), heatmaps.copy(), kernel_size)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kernel_size", [11, 17])
def test_dark_matches_mmpose_0x(kernel_size: int, device: str) -> None:
    heatmaps, centers = gaussian_heatmaps()
    expected: FloatArray = reference_dark(heatmaps, kernel_size)
    decoder: VitPoseKeypointDecoder = VitPoseKeypointDecoder(VitPoseParameters(dark_kernel_size=kernel_size))
    keypoints: CropKeypoints = decode_heatmaps(decoder, heatmaps, device)
    is_valid: BoolArray = keypoints.is_valid.cpu().numpy()
    located: FloatArray = heatmap_pixels(keypoints, 64, 48)
    # Both sides blur and take logarithms in float32 and solve the step in float64; the blurs sum in different orders,
    # which moves log-heatmaps by ~1e-7 and the refined points by well under 1e-3 heatmap pixels.
    np.testing.assert_allclose(located[is_valid], np.asarray(expected, dtype=np.float64)[is_valid], rtol=0.0, atol=1e-3)
    # The refinement improves on the integer maxima: it lands near the true centers of the noisy Gaussians.
    errors: FloatArray = np.linalg.norm(located - centers, axis=-1)[is_valid]
    assert float(np.median(errors)) < 0.25


def test_heatmap_decoder_rejects_bad_settings_and_outputs() -> None:
    for kernel_size in (0, 10):
        with pytest.raises(ValueError, match="odd"):
            VitPoseParameters(dark_kernel_size=kernel_size)
    with pytest.raises(ValueError, match="shape"):
        VitPoseKeypointDecoder(VitPoseParameters()).decode({"heatmaps": torch.zeros(2, 5, 1, 8)})


def test_dark_leaves_singular_hessians_unrefined() -> None:
    # Around a maximum of 1 (log 0), the float32 logarithms of these values are exactly -2^-24 and -2^-23, which makes
    # dxx = dyy = -2^-23 + eps = 0 and dxy = 0: a singular Hessian, on which np.linalg.inv raises in the reference.
    heatmaps: torch.Tensor = torch.full((1, 1, 5, 5), 0.5, dtype=torch.float32)
    heatmaps[0, 0, 2, 2] = 1.0
    for row, column in ((2, 1), (2, 3), (1, 2), (3, 2)):
        heatmaps[0, 0, row, column] = 1.0 - 2.0**-24
    heatmaps[0, 0, 1, 1] = 1.0 - 2.0**-23
    heatmaps[0, 0, 3, 3] = 1.0 - 2.0**-23
    logs: FloatArray = torch.log(heatmaps).double().numpy()[0, 0]
    epsilon: float = float(np.finfo(np.float32).eps)
    assert logs[2, 1] - 2.0 * logs[2, 2] + logs[2, 3] + epsilon == 0.0
    locations: torch.Tensor = torch.tensor([[[2.0, 2.0]]])
    # A kernel of size 1 leaves the heatmap as it is.
    refined: torch.Tensor = VitPoseDarkRefiner(kernel_size=1).refine(locations, heatmaps, torch.tensor([[True]]))
    torch.testing.assert_close(refined, locations)


def test_dark_keeps_invalid_locations_and_dtype() -> None:
    heatmaps, _ = gaussian_heatmaps(7)
    locations: torch.Tensor = torch.full((3, 5, 2), -1.0)
    is_valid: torch.Tensor = torch.zeros((3, 5), dtype=torch.bool)
    refined: torch.Tensor = VitPoseDarkRefiner(kernel_size=11).refine(locations, torch.from_numpy(heatmaps), is_valid)
    assert refined.dtype == torch.float32
    torch.testing.assert_close(refined, locations)


@pytest.mark.parametrize("kernel_size", [1, 3, 5, 7, 9, 11, 17])
def test_dark_smooths_like_cv2_gaussian_blur(kernel_size: int, monkeypatch: pytest.MonkeyPatch) -> None:
    heatmaps: FloatArray = np.random.default_rng(0).uniform(0.1, 1.0, size=(1, 3, 64, 48)).astype(np.float32)
    logarithms: list[torch.Tensor] = []
    original: Callable[[torch.Tensor], torch.Tensor] = torch.log

    def recording(values: torch.Tensor) -> torch.Tensor:
        logarithms.append(values)
        return original(values)

    monkeypatch.setattr(torch, "log", recording)
    VitPoseDarkRefiner(kernel_size).refine(
        torch.zeros((1, 3, 2)), torch.from_numpy(heatmaps), torch.ones((1, 3), dtype=torch.bool)
    )
    expected: FloatArray = np.empty((3, 64, 48), dtype=np.float32)
    for index in range(3):
        expected[index] = cv2.GaussianBlur(heatmaps[0, index], (kernel_size, kernel_size), 0)
    # Both sides sum float32 products in different orders, a few float32 ulps of values in [0, 1].
    np.testing.assert_allclose(logarithms[0].numpy()[0], expected, rtol=0.0, atol=2e-6)
