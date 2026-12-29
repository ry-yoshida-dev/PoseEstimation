import math
from dataclasses import dataclass

from image_tools import SamplingLibrary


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
    sampler : SamplingLibrary | None
        Which implementation samples the crops of images given to the NumPy API; the tensor API samples on the device.
        None takes OpenCV for a model on the CPU, where it is several times faster, and PyTorch for any other device.

    Raises
    ------
    ValueError
        If ``padding`` is not positive and finite.
    """

    padding: float = 1.25
    sampler: SamplingLibrary | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.padding) and self.padding > 0.0):
            raise ValueError(f"padding must be positive and finite. got {self.padding}")
