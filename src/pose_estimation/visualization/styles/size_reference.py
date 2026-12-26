from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import FloatArray

from .reference_length import ReferenceLength


@dataclass(frozen=True)
class SizeReference:
    """
    How the reference length of every person is measured.

    The size ratios of :class:`PoseStyle` are tuned for a reference about the diagonal of a whole person, which is
    what ``PER_POSE`` measures; ``image_share`` and ``fixed_pixels`` express the other references in that unit.

    Attributes
    ----------
    kind : ReferenceLength
        What the reference length is.
    image_share : float
        Fraction of the image diagonal used as everybody's reference for ``IMAGE_DIAGONAL``, the size of a typical
        person relative to the image.
    fixed_pixels : float
        Reference length in pixels for ``FIXED_PIXELS``.

    Raises
    ------
    ValueError
        If ``image_share`` or ``fixed_pixels`` is not positive and finite.
    """

    kind: ReferenceLength = ReferenceLength.PER_POSE
    image_share: float = 0.5
    fixed_pixels: float = 400.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.image_share) and self.image_share > 0.0):
            raise ValueError(f"image_share must be positive and finite. got {self.image_share}")
        if not (math.isfinite(self.fixed_pixels) and self.fixed_pixels > 0.0):
            raise ValueError(f"fixed_pixels must be positive and finite. got {self.fixed_pixels}")

    def lengths(self, person_diagonals: FloatArray, width: int, height: int) -> FloatArray:
        """
        Measure the reference length of every person.

        Parameters
        ----------
        person_diagonals : FloatArray
            Diagonal of each person's box in pixels, shape (N,); NaN for persons without one.
        width : int
            Width in pixels of the image drawn on.
        height : int
            Height in pixels of the image drawn on.

        Returns
        -------
        FloatArray
            Lengths in pixels, shape (N,); NaN where ``PER_POSE`` has no diagonal.
        """
        match self.kind:
            case ReferenceLength.PER_POSE:
                return np.asarray(person_diagonals, dtype=np.float64)
            case ReferenceLength.IMAGE_DIAGONAL:
                return np.full(person_diagonals.shape, math.hypot(width, height) * self.image_share)
            case ReferenceLength.FIXED_PIXELS:
                return np.full(person_diagonals.shape, self.fixed_pixels)
