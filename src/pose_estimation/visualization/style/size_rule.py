from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import FloatArray


@dataclass(frozen=True)
class SizeRule:
    """
    Size of something the visualizer draws, such as a line, relative to the person and within pixel bounds.

    The ratio makes the size follow the resolution; the bounds keep tiny persons legible and huge ones from turning
    into blobs. Within the bounds, scaling the image scales the size by the same factor.

    Attributes
    ----------
    ratio : float
        Size as a fraction of the reference length.
    minimum : float
        Smallest size in pixels.
    maximum : float
        Largest size in pixels; may be infinite.

    Raises
    ------
    ValueError
        If ``ratio`` is negative or not finite, or the bounds are negative or out of order.
    """

    ratio: float
    minimum: float = 0.0
    maximum: float = math.inf

    def __post_init__(self) -> None:
        if not (math.isfinite(self.ratio) and self.ratio >= 0.0):
            raise ValueError(f"ratio must be non-negative and finite. got {self.ratio}")
        if not (math.isfinite(self.minimum) and 0.0 <= self.minimum <= self.maximum):
            raise ValueError(f"bounds must satisfy 0 <= minimum <= maximum. got {self.minimum}, {self.maximum}")

    def pixels(self, references: FloatArray) -> FloatArray:
        """
        Compute the size for each reference length.

        Parameters
        ----------
        references : FloatArray
            Reference lengths in pixels, any shape; NaN stays NaN.

        Returns
        -------
        FloatArray
            Sizes in pixels, of the same shape.
        """
        return np.clip(np.asarray(references, dtype=np.float64) * self.ratio, self.minimum, self.maximum)
