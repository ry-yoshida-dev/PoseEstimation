from dataclasses import dataclass

from .crop_alignment import CropAlignment
from .crop_sampler import CropSampler


@dataclass(frozen=True, kw_only=True)
class CropSettings:
    """
    How a top-down estimator cuts persons out of images: the ``cropping`` section of its settings.

    Attributes
    ----------
    padding : float
        Factor enlarging each person box before the crop is widened or heightened to the input's aspect ratio, 1.25
        for every model here (mmpose ``GetBBoxCenterScale(padding=1.25)``, transformers ``padding_factor``). Crops
        handed over by the caller are padded alike, as mmpose's ``inference_topdown`` pads the box of a whole image.
    alignment : CropAlignment
        How input pixels align with the crop region. Each model learned one alignment, which its decoder inverts:
        ``unbiased`` for ViTPose and ``standard`` for the RTMPose family (``TopDownMethod.trained_alignment``), as
        every preset sets it. It stays configurable for models of the same families trained otherwise; another value
        than the trained one shifts keypoints by a fraction of an input pixel.
    sampler : CropSampler
        Which implementation samples the crops of images given to the NumPy API; the tensor API samples on the device.

    Raises
    ------
    ValueError
        If ``padding`` is not positive.
    """

    padding: float = 1.25
    alignment: CropAlignment = CropAlignment.STANDARD
    sampler: CropSampler = CropSampler.TORCH

    def __post_init__(self) -> None:
        if not self.padding > 0.0:
            raise ValueError(f"padding must be positive. got {self.padding}")
