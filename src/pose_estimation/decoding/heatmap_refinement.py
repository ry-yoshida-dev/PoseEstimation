from __future__ import annotations

from enum import Enum

import torch

from .blur_border import BlurBorder
from .gaussian_blur import GaussianBlur


class HeatmapRefinement(Enum):
    """
    Sub-pixel refinement of heatmap maxima.

    The DARK variants (Zhang et al., CVPR 2020, in the unbiased form of Huang et al., CVPR 2020) smooth the heatmaps,
    take their logarithm and move each maximum by one Newton step of the log-heatmap's second-order Taylor expansion.
    They differ only in how they smooth, which shifts results by hundredths of a heatmap pixel.

    Attributes
    ----------
    NONE : str
        Integer maxima.
    DARK : str
        mmpose 1.x ``refine_keypoints_dark_udp`` (``mmpose/codecs/utils/refinement.py``) with ``gaussian_blur``: an
        OpenCV kernel over zero-padded maps, rescaled to keep each map's maximum. The decoder of mmpose 1.x configs.
    DARK_LEGACY : str
        mmpose 0.x ``post_dark_udp``: an OpenCV kernel with OpenCV's reflected border, without rescaling. The decoder
        the ViTPose paper was evaluated with (ViTPose repository, ``test_cfg`` ``use_udp=True``,
        ``modulate_kernel=11``), also used by rtmlib.
    DARK_TRANSFORMERS : str
        transformers ``post_dark_unbiased_data_processing``: SciPy's ``gaussian_filter`` with ``sigma=0.8`` and
        radius ``(kernel_size - 1) // 2`` over symmetrically reflected maps, without rescaling.
    """

    NONE = "none"
    DARK = "dark"
    DARK_LEGACY = "dark_legacy"
    DARK_TRANSFORMERS = "dark_transformers"

    def blur(self, kernel_size: int) -> GaussianBlur | None:
        """
        Build the Gaussian blur the variant smooths heatmaps with before its Taylor step.

        Parameters
        ----------
        kernel_size : int
            Odd Gaussian kernel size, 11 for heatmaps trained with sigma 2.

        Returns
        -------
        GaussianBlur | None
            The blur, or None for ``NONE``, which does not smooth.

        Raises
        ------
        ValueError
            If ``kernel_size`` is not a positive odd integer.
        """
        match self:
            case HeatmapRefinement.NONE:
                return None
            case HeatmapRefinement.DARK:
                return GaussianBlur.opencv(kernel_size, BlurBorder.ZERO)
            case HeatmapRefinement.DARK_LEGACY:
                return GaussianBlur.opencv(kernel_size, BlurBorder.REFLECT_101)
            case HeatmapRefinement.DARK_TRANSFORMERS:
                return GaussianBlur.of_sigma(0.8, (kernel_size - 1) // 2, BlurBorder.SYMMETRIC)

    def smooth(self, heatmaps: torch.Tensor, blur: GaussianBlur) -> torch.Tensor:
        """
        Smooth heatmaps as the variant does before its Taylor step.

        Parameters
        ----------
        heatmaps : torch.Tensor
            Floating-point heatmaps of shape (N, K, H, W).
        blur : GaussianBlur
            The variant's blur, from :meth:`blur`; its owner keeps it so that its kernel is uploaded once per device.

        Returns
        -------
        torch.Tensor
            Smoothed heatmaps of the same shape; ``DARK`` rescales each map to keep its maximum.
        """
        batch, keypoints, height, width = heatmaps.shape
        maps: torch.Tensor = heatmaps.reshape(batch * keypoints, height, width)
        blurred: torch.Tensor = blur.apply(maps)
        if self is HeatmapRefinement.DARK:
            original_max: torch.Tensor = maps.amax(dim=(1, 2), keepdim=True)
            blurred = blurred * (original_max / blurred.amax(dim=(1, 2), keepdim=True))
        return blurred.reshape(batch, keypoints, height, width)
