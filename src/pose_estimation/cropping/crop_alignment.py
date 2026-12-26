from __future__ import annotations

from enum import Enum


class CropAlignment(Enum):
    """
    How the pixels of a model input are aligned with the region of the image they were sampled from.

    Both map the region's center to the input's center; they differ in which input coordinates the region's edges
    reach, which the model learned and its decoder must invert.

    Attributes
    ----------
    STANDARD : str
        The region of width ``s`` spans input coordinates ``[0, W]``: image ``x = x' * s / W + c - s / 2``. mmpose's
        ``get_warp_matrix`` (``TopdownAffine`` with ``use_udp=False``), used by RTMPose, RTMW, DWPose and RTMO.
    UNBIASED : str
        Unbiased data processing (Huang et al., CVPR 2020): the region spans pixel centers ``[0, W - 1]``, so image
        ``x = x' * s / (W - 1) + c - s / 2``. mmpose's ``get_udp_warp_matrix`` and transformers' ViTPose processor
        (``get_warp_matrix`` with ``size - 1``), used by ViTPose.
    """

    STANDARD = "standard"
    UNBIASED = "unbiased"

    def pixel_span(self, size: int) -> float:
        """
        Input coordinate the far edge of the region maps to.

        Parameters
        ----------
        size : int
            Input width or height in pixels.

        Returns
        -------
        float
            ``size`` for ``STANDARD``, ``size - 1`` for ``UNBIASED``.
        """
        match self:
            case CropAlignment.STANDARD:
                return float(size)
            case CropAlignment.UNBIASED:
                return float(size - 1)
