from types import ModuleType

import cv2
import numpy as np
import pytest
import torch
from array_type import FloatArray

from pose_estimation.decoding import BlurBorder, GaussianBlur

OPENCV_BORDERS: dict[BlurBorder, int] = {
    BlurBorder.REFLECT_101: cv2.BORDER_REFLECT_101,
    BlurBorder.SYMMETRIC: cv2.BORDER_REFLECT,
    BlurBorder.ZERO: cv2.BORDER_CONSTANT,
}
SCIPY_MODES: dict[BlurBorder, str] = {
    BlurBorder.REFLECT_101: "mirror",
    BlurBorder.SYMMETRIC: "reflect",
    BlurBorder.ZERO: "constant",
}


def random_maps(seed: int = 0, count: int = 3, height: int = 64, width: int = 48) -> FloatArray:
    return np.random.default_rng(seed).uniform(0.0, 1.0, size=(count, height, width)).astype(np.float32)


def blur(gaussian: GaussianBlur, maps: FloatArray) -> FloatArray:
    return gaussian.apply(torch.from_numpy(maps)).numpy()


@pytest.mark.parametrize("border", list(BlurBorder))
@pytest.mark.parametrize("kernel_size", [1, 3, 5, 7, 9, 11, 17])
def test_opencv_kernels_match_cv2_gaussian_blur(border: BlurBorder, kernel_size: int) -> None:
    maps: FloatArray = random_maps()
    blurred: list[FloatArray] = []
    for index in range(maps.shape[0]):
        heatmap: FloatArray = np.ascontiguousarray(maps[index], dtype=np.float32)
        kernel: tuple[int, int] = (kernel_size, kernel_size)
        blurred.append(
            np.asarray(cv2.GaussianBlur(heatmap, kernel, 0, borderType=OPENCV_BORDERS[border]), dtype=np.float32)
        )
    expected: FloatArray = np.stack(blurred)
    # Sizes up to 9 use OpenCV's fixed kernels, larger ones its sigma rule; both sides sum float32 products
    # in different orders, a few float32 ulps of values in [0, 1].
    np.testing.assert_allclose(blur(GaussianBlur.opencv(kernel_size, border), maps), expected, rtol=0.0, atol=2e-6)


@pytest.mark.parametrize("kernel_size", [1, 3, 5, 7, 9, 11, 17])
def test_opencv_weights_match_get_gaussian_kernel(kernel_size: int) -> None:
    expected: FloatArray = np.asarray(cv2.getGaussianKernel(kernel_size, 0, ktype=cv2.CV_64F), dtype=np.float64).ravel()
    weights: FloatArray = np.asarray(GaussianBlur.opencv(kernel_size, BlurBorder.ZERO).weights)
    np.testing.assert_allclose(weights, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("border", list(BlurBorder))
@pytest.mark.parametrize(("sigma", "radius"), [(0.8, 5), (0.8, 1), (2.0, 5), (3.0, 8)])
def test_sigma_kernels_match_scipy_gaussian_filter(border: BlurBorder, sigma: float, radius: int) -> None:
    ndimage: ModuleType = pytest.importorskip("scipy.ndimage")
    maps: FloatArray = random_maps(1).astype(np.float64)
    expected: FloatArray = np.stack(
        [
            ndimage.gaussian_filter(heatmap, sigma=sigma, radius=radius, mode=SCIPY_MODES[border], cval=0.0)
            for heatmap in maps
        ]
    )
    np.testing.assert_allclose(blur(GaussianBlur.of_sigma(sigma, radius, border), maps), expected, atol=1e-12)


def test_blur_keeps_device_and_dtype() -> None:
    maps: torch.Tensor = torch.from_numpy(random_maps(2)).double()
    blurred: torch.Tensor = GaussianBlur.opencv(11, BlurBorder.REFLECT_101).apply(maps)
    assert blurred.dtype == torch.float64
    assert blurred.shape == maps.shape
    assert GaussianBlur.opencv(11, BlurBorder.ZERO).radius == 5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_blur_on_cuda_matches_cpu() -> None:
    maps: torch.Tensor = torch.from_numpy(random_maps(3))
    gaussian: GaussianBlur = GaussianBlur.opencv(11, BlurBorder.SYMMETRIC)
    torch.testing.assert_close(gaussian.apply(maps.cuda()).cpu(), gaussian.apply(maps), rtol=0.0, atol=1e-6)


def test_invalid_kernels_are_rejected() -> None:
    with pytest.raises(ValueError, match="odd"):
        GaussianBlur.opencv(4, BlurBorder.ZERO)
    with pytest.raises(ValueError, match="odd"):
        GaussianBlur.opencv(0, BlurBorder.ZERO)
    with pytest.raises(ValueError, match="sigma"):
        GaussianBlur.of_sigma(0.0, 3, BlurBorder.ZERO)
    with pytest.raises(ValueError, match="radius"):
        GaussianBlur.of_sigma(1.0, -1, BlurBorder.ZERO)
    with pytest.raises(ValueError, match="odd length"):
        GaussianBlur(weights=(0.5, 0.5), border=BlurBorder.ZERO)
    with pytest.raises(ValueError, match="sum to one"):
        GaussianBlur(weights=(0.5, 0.5, 0.5), border=BlurBorder.ZERO)
