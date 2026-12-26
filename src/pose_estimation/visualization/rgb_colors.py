from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from array_type import UInt8Array
from color import ColorContainer, ColorType


class RGBColors:
    """
    Conversion of color containers into the RGB arrays that per-item drawing takes.
    """

    @staticmethod
    def of(colors: Sequence[ColorContainer[ColorType]]) -> UInt8Array:
        """
        Convert colors to one RGB array.

        Parameters
        ----------
        colors : Sequence[ColorContainer[ColorType]]
            Colors in any representation; alpha is dropped.

        Returns
        -------
        UInt8Array
            RGB values, shape (len(colors), 3).
        """
        rgb_colors = [color.to_rgb_int for color in colors]
        return np.asarray([(rgb.r, rgb.g, rgb.b) for rgb in rgb_colors], dtype=np.uint8).reshape(-1, 3)
