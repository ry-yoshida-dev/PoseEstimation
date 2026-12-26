from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar

import torch
import torch.nn.functional as functional

from ..tensors import DeviceConstant
from .blur_border import BlurBorder


@dataclass(frozen=True)
class GaussianBlur:
    """
    Separable Gaussian blur of heatmaps.

    Separable Gaussian blur of 2D maps on any device, matching OpenCV's ``GaussianBlur`` and SciPy's
    ``gaussian_filter``.

    Attributes
    ----------
    weights : tuple[float, ...]
        Normalized 1D kernel, of odd length.
    border : BlurBorder
        Values assumed beyond the edges.

    Raises
    ------
    ValueError
        If the kernel has an even length or does not sum to one.
    """

    weights: tuple[float, ...]
    border: BlurBorder
    # cv2.getGaussianKernel uses these fixed kernels for sizes up to 9 when sigma is not positive: the
    # small_gaussian_tab of OpenCV 4.x (verified against the 4.8 source) and of the wheels installed here,
    # checked in tests/test_gaussian_blur.py.
    OPENCV_SMALL_KERNELS: ClassVar[dict[int, tuple[float, ...]]] = {
        1: (1.0,),
        3: (0.25, 0.5, 0.25),
        5: (0.0625, 0.25, 0.375, 0.25, 0.0625),
        7: (0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125),
        9: (0.015625, 0.05078125, 0.1171875, 0.19921875, 0.234375, 0.19921875, 0.1171875, 0.05078125, 0.015625),
    }

    def __post_init__(self) -> None:
        if len(self.weights) % 2 == 0:
            raise ValueError(f"the kernel must have an odd length. got {len(self.weights)}")
        if not math.isclose(sum(self.weights), 1.0, rel_tol=1e-9):
            raise ValueError(f"the kernel must sum to one. got {sum(self.weights)}")

    @classmethod
    def opencv(cls, kernel_size: int, border: BlurBorder) -> GaussianBlur:
        """
        Build the kernel of ``cv2.GaussianBlur(maps, (kernel_size, kernel_size), 0)``.

        OpenCV derives ``sigma = 0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8``, 2.0 for the size 11 of DARK, and takes
        fixed kernels for sizes up to 9 (``cv2.getGaussianKernel``).

        Parameters
        ----------
        kernel_size : int
            Odd kernel size.
        border : BlurBorder
            Values assumed beyond the edges.

        Returns
        -------
        GaussianBlur
            The blur.

        Raises
        ------
        ValueError
            If ``kernel_size`` is not a positive odd integer.
        """
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer. got {kernel_size}")
        small: tuple[float, ...] | None = cls.OPENCV_SMALL_KERNELS.get(kernel_size)
        if small is not None:
            return cls(weights=small, border=border)
        sigma: float = 0.3 * ((kernel_size - 1) * 0.5 - 1.0) + 0.8
        return cls.of_sigma(sigma, (kernel_size - 1) // 2, border)

    @classmethod
    def of_sigma(cls, sigma: float, radius: int, border: BlurBorder) -> GaussianBlur:
        """
        Build a normalized Gaussian kernel of a given sigma and radius.

        The kernel is ``exp(-x^2 / (2 sigma^2))`` over ``[-radius, radius]``, normalized, as OpenCV computes it for a
        positive sigma and SciPy's ``gaussian_filter(sigma=sigma, radius=radius)`` does.

        Parameters
        ----------
        sigma : float
            Standard deviation in pixels.
        radius : int
            Half width of the kernel.
        border : BlurBorder
            Values assumed beyond the edges.

        Returns
        -------
        GaussianBlur
            The blur.

        Raises
        ------
        ValueError
            If ``sigma`` is not positive or ``radius`` is negative.
        """
        if not sigma > 0.0 or radius < 0:
            raise ValueError(f"sigma must be positive and radius non-negative. got {sigma} and {radius}")
        values: list[float] = [
            math.exp(-(offset * offset) / (2.0 * sigma * sigma)) for offset in range(-radius, radius + 1)
        ]
        total: float = sum(values)
        return cls(weights=tuple(value / total for value in values), border=border)

    @property
    def radius(self) -> int:
        """
        Half width of the kernel.

        Returns
        -------
        int
            ``(len(weights) - 1) // 2``.
        """
        return (len(self.weights) - 1) // 2

    def apply(self, maps: torch.Tensor) -> torch.Tensor:
        """
        Blur maps.

        The kernel is uploaded on the first call per device and dtype and kept by this object, so later calls do not
        make the host wait for the device.

        Parameters
        ----------
        maps : torch.Tensor
            Floating-point maps of shape (B, H, W).

        Returns
        -------
        torch.Tensor
            Blurred maps of the same shape and dtype.
        """
        radius: int = self.radius
        kernel: torch.Tensor = self._kernel.on(maps.device, maps.dtype)
        padded: torch.Tensor = self.border.pad(maps, radius).unsqueeze(1)
        rows: torch.Tensor = functional.conv2d(padded, kernel.reshape(1, 1, 1, -1))
        return functional.conv2d(rows, kernel.reshape(1, 1, -1, 1)).squeeze(1)

    @cached_property
    def _kernel(self) -> DeviceConstant:
        return DeviceConstant(self.weights, (len(self.weights),))
