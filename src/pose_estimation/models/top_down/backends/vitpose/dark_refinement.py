from __future__ import annotations

from typing import ClassVar

import cv2
import torch
import torch.nn.functional as functional
from inference_engine import DeviceConstant, WidestFloat


class VitPoseDarkRefinement:
    """
    Moves ViTPose keypoints from the highest heatmap pixel to the peak between the pixels (DARK).

    A trained heatmap is roughly a Gaussian around the keypoint, whose logarithm is a parabola: the slope and curvature
    at the highest pixel tell where its top lies (Zhang et al., CVPR 2020, in the unbiased form of Huang et al.,
    CVPR 2020). Noise in a predicted heatmap would spoil both, so the heatmap is smoothed first.

    This vectorizes mmpose 0.x ``post_dark_udp``, which the ViTPose repository evaluates with (``use_udp=True``,
    ``modulate_kernel=11``): ``cv2.GaussianBlur`` with its reflected border, values clipped to ``[0.001, 50]``,
    logarithm, edge padding by one pixel, central differences for the gradient and the Hessian at the integer maximum,
    and ``x -= (H + eps I)^-1 g`` with ``eps`` the ``float32`` machine epsilon. The step is solved in ``float64`` as
    there, except on Apple MPS devices, which lack it.

    Parameters
    ----------
    kernel_size : int
        Odd size of the smoothing kernel in heatmap pixels, 11 for heatmaps trained with sigma 2.

    Raises
    ------
    ValueError
        If ``kernel_size`` is not a positive odd integer.
    """

    CLIP_MIN: ClassVar[float] = 0.001
    CLIP_MAX: ClassVar[float] = 50.0

    def __init__(self, kernel_size: int = 11) -> None:
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer. got {kernel_size}")
        self.kernel_size: int = kernel_size
        # Sigma 0 lets OpenCV derive it from the size, as the reference does.
        weights: tuple[float, ...] = tuple(
            float(weight) for weight in cv2.getGaussianKernel(kernel_size, 0, ktype=cv2.CV_64F).ravel()
        )
        self._kernel: DeviceConstant = DeviceConstant(weights, (kernel_size,))

    def refine(self, locations: torch.Tensor, heatmaps: torch.Tensor, is_valid: torch.Tensor) -> torch.Tensor:
        """
        Refine integer maxima.

        Parameters
        ----------
        locations : torch.Tensor
            Integer-valued maxima (x, y) in heatmap pixels, shape (N, K, 2).
        heatmaps : torch.Tensor
            Heatmaps the model predicted, shape (N, K, H, W).
        is_valid : torch.Tensor
            Boolean of shape (N, K); other locations are returned unchanged.

        Returns
        -------
        torch.Tensor
            Refined locations of shape (N, K, 2), in the dtype of ``locations``. Where the Hessian is singular, which
            makes NumPy raise in the reference, the location is left unrefined.
        """
        batch, keypoints, height, width = heatmaps.shape
        dtype: torch.dtype = WidestFloat.of(heatmaps.device)
        logs: torch.Tensor = torch.log(self._smooth(heatmaps).clamp(self.CLIP_MIN, self.CLIP_MAX))
        padded: torch.Tensor = functional.pad(
            logs.reshape(batch * keypoints, 1, height, width), (1, 1, 1, 1), mode="replicate"
        ).reshape(batch, keypoints, -1)
        stride: int = width + 2
        x: torch.Tensor = torch.where(is_valid, locations[..., 0], 0).long()
        y: torch.Tensor = torch.where(is_valid, locations[..., 1], 0).long()
        index: torch.Tensor = (y + 1) * stride + (x + 1)

        def at(offset: int) -> torch.Tensor:
            return torch.gather(padded, 2, (index + offset).unsqueeze(-1)).squeeze(-1).to(dtype)

        center: torch.Tensor = at(0)
        right: torch.Tensor = at(1)
        left: torch.Tensor = at(-1)
        down: torch.Tensor = at(stride)
        up: torch.Tensor = at(-stride)
        down_right: torch.Tensor = at(stride + 1)
        up_left: torch.Tensor = at(-stride - 1)
        gradient_x: torch.Tensor = 0.5 * (right - left)
        gradient_y: torch.Tensor = 0.5 * (down - up)
        epsilon: float = float(torch.finfo(torch.float32).eps)
        dxx: torch.Tensor = right - 2.0 * center + left + epsilon
        dyy: torch.Tensor = down - 2.0 * center + up + epsilon
        dxy: torch.Tensor = 0.5 * (down_right - right - down + center + center - left - up + up_left)
        determinant: torch.Tensor = dxx * dyy - dxy * dxy
        is_invertible: torch.Tensor = is_valid & (determinant != 0.0)
        safe: torch.Tensor = torch.where(is_invertible, determinant, 1.0)
        step_x: torch.Tensor = (dyy * gradient_x - dxy * gradient_y) / safe
        step_y: torch.Tensor = (dxx * gradient_y - dxy * gradient_x) / safe
        step: torch.Tensor = torch.where(is_invertible.unsqueeze(-1), torch.stack((step_x, step_y), dim=-1), 0.0)
        return (locations.to(dtype) - step).to(locations.dtype)

    def _smooth(self, heatmaps: torch.Tensor) -> torch.Tensor:
        batch, keypoints, height, width = heatmaps.shape
        radius: int = self.kernel_size // 2
        kernel: torch.Tensor = self._kernel.on(heatmaps.device, heatmaps.dtype)
        maps: torch.Tensor = heatmaps.reshape(batch * keypoints, 1, height, width)
        padded: torch.Tensor = functional.pad(maps, (radius, radius, radius, radius), mode="reflect")
        rows: torch.Tensor = functional.conv2d(padded, kernel.reshape(1, 1, 1, -1))
        return functional.conv2d(rows, kernel.reshape(1, 1, -1, 1)).reshape(batch, keypoints, height, width)
