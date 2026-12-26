from __future__ import annotations

import torch
import torch.nn.functional as functional

from ..tensors import CoordinateDtype


class TaylorRefinement:
    """
    The Newton step of DARK on log-heatmaps, shared by its variants and computed on the device of the heatmaps.

    This vectorizes the loop of mmpose's ``refine_keypoints_dark_udp``, mmpose 0.x ``post_dark_udp`` and transformers'
    ``post_dark_unbiased_data_processing``: heatmaps clipped to ``[0.001, 50]``, logarithm, edge padding by one pixel,
    central differences for the gradient and the Hessian at the integer maximum, and ``x -= (H + eps I)^-1 g`` with
    ``eps`` the ``float32`` machine epsilon. The references compute the step in ``float64`` (NumPy promotes the
    Hessian when adding ``eps * I``); so does this, except on Apple MPS devices, which lack ``float64``.
    """

    CLIP_MIN: float = 0.001
    CLIP_MAX: float = 50.0

    @classmethod
    def refine(cls, locations: torch.Tensor, heatmaps: torch.Tensor, is_valid: torch.Tensor) -> torch.Tensor:
        """
        Refine integer maxima.

        Parameters
        ----------
        locations : torch.Tensor
            Integer-valued maxima (x, y) in heatmap pixels, shape (N, K, 2).
        heatmaps : torch.Tensor
            Smoothed heatmaps of shape (N, K, H, W).
        is_valid : torch.Tensor
            Boolean of shape (N, K); other locations are returned unchanged.

        Returns
        -------
        torch.Tensor
            Refined locations of shape (N, K, 2), in the dtype of ``locations``. Where the Hessian is singular, which
            makes NumPy raise in the references, the location is left unrefined.
        """
        batch, keypoints, height, width = heatmaps.shape
        dtype: torch.dtype = CoordinateDtype.of(heatmaps.device)
        logs: torch.Tensor = torch.log(heatmaps.clamp(cls.CLIP_MIN, cls.CLIP_MAX))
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
