from __future__ import annotations

from enum import Enum


class SamplingLibrary(Enum):
    """
    Which library cuts the inputs of the estimators out of images: OpenCV on the host or PyTorch on the device.

    The tensor APIs of the estimators always sample with ``TORCH``, on the device of the images.

    Attributes
    ----------
    OPENCV : str
        ``cv2.warpAffine`` with bilinear interpolation and a constant border on the host, exactly as mmpose's
        ``TopdownAffine``, rtmlib and the original ViTPose code sample; transformers' ViTPose processor emulates it with
        SciPy. OpenCV quantizes source positions to 1/32 pixel and rounds to 8 bits.
    TORCH : str
        ``torch.nn.functional.grid_sample`` with bilinear interpolation and zero padding, on the device the model runs
        on, so only the original images are copied there; with 8-bit images the result is rounded to integers as
        OpenCV does. It matches ``OPENCV`` to within one intensity level.
    """

    OPENCV = "opencv"
    TORCH = "torch"
