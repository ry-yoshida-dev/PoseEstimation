from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import FloatArray, UInt8Array
from color import CategoricalPalette
from color.container import Hex

_VIRIDIS: tuple[Hex, ...] = tuple(
    Hex(value=value)
    for value in (
        "#440154",
        "#472d7b",
        "#3b528b",
        "#2c728e",
        "#21918c",
        "#28ae80",
        "#5ec962",
        "#addc30",
        "#fde725",
    )
)


@dataclass(frozen=True)
class ConfidencePalette:
    """
    Colors that tell the score of a keypoint: a continuous scale through evenly spaced colors.

    The default is Matplotlib's viridis, from purple at 0 to yellow at 1. The visualizer passes
    ``PoseResult.normalized_scores``, which lie in ``[0, 1]``.

    Attributes
    ----------
    colors : tuple[Hex, ...]
        Colors from ``low_score`` to ``high_score``, at least two.
    low_score : float
        Score of the first color; lower scores get it too.
    high_score : float
        Score of the last color; higher scores get it too.

    Raises
    ------
    ValueError
        If there are fewer than two colors, the scores are not finite or ``low_score`` is not below ``high_score``.
    """

    colors: tuple[Hex, ...] = _VIRIDIS
    low_score: float = 0.0
    high_score: float = 1.0

    def __post_init__(self) -> None:
        if len(self.colors) < 2:
            raise ValueError(f"colors must hold at least two colors. got {len(self.colors)}")
        if not (math.isfinite(self.low_score) and math.isfinite(self.high_score) and self.low_score < self.high_score):
            raise ValueError(
                f"low_score must be below high_score and both finite. got {self.low_score}, {self.high_score}"
            )

    def colors_of(self, scores: FloatArray) -> UInt8Array:
        """
        Compute the color of every score.

        Parameters
        ----------
        scores : FloatArray
            Keypoint scores, any shape; NaN counts as the lowest score.

        Returns
        -------
        UInt8Array
            RGB colors, the shape of ``scores`` with a last axis of 3.
        """
        stops: UInt8Array = CategoricalPalette.from_colors(self.colors).rgb
        positions: FloatArray = np.linspace(self.low_score, self.high_score, len(stops))
        known: FloatArray = np.nan_to_num(scores, nan=self.low_score)
        channels: list[FloatArray] = [np.interp(known, positions, stops[:, channel]) for channel in range(3)]
        return np.rint(np.stack(channels, axis=-1)).astype(np.uint8)
