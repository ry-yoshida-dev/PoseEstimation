from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from array_type import FloatArray


@dataclass(frozen=True, eq=False)
class FloorGrid:
    """
    Round grid on the floor under the poses, which shows their scale and the direction of the view.

    Attributes
    ----------
    starts : FloatArray
        First end of every line, shape (L, 3), in the axes right, down and forward.
    ends : FloatArray
        Second end of every line, shape (L, 3).
    """

    EXTENT: ClassVar[float] = 1.3
    """Radius of the floor relative to that of the scene."""
    CELLS: ClassVar[int] = 6
    """Fewest cells across the floor."""

    starts: FloatArray
    ends: FloatArray

    @classmethod
    def under(cls, center: FloatArray, radius: float, height: float) -> FloorGrid:
        """
        Lay out the grid.

        Its cells measure 1, 2 or 5 times a power of ten, half a meter under one standing person.

        Parameters
        ----------
        center : FloatArray
            Center of the scene, shape (3,).
        radius : float
            Radius of the scene.
        height : float
            Position of the floor along the axis pointing down.

        Returns
        -------
        FloorGrid
            The grid.
        """
        extent: float = radius * cls.EXTENT
        largest: float = 2.0 * extent / cls.CELLS
        power: float = 10.0 ** math.floor(math.log10(largest))
        cell: float = max(factor * power for factor in (1.0, 2.0, 5.0) if factor * power <= largest)
        lines: list[FloatArray] = []
        for axis, other in ((0, 2), (2, 0)):
            # Lines lie at multiples of the cell size, so the grid stays in place when persons move.
            first: int = math.ceil((center[axis] - extent) / cell)
            last: int = math.floor((center[axis] + extent) / cell)
            positions: FloatArray = np.arange(first, last + 1, dtype=np.float64) * cell
            half: FloatArray = np.sqrt(np.maximum(extent**2 - np.square(positions - center[axis]), 0.0))
            ends: FloatArray = np.full((2, len(positions), 3), height, dtype=np.float64)
            ends[:, :, axis] = positions
            ends[:, :, other] = center[other] + np.stack((-half, half))
            lines.append(ends)
        starts, stops = np.concatenate(lines, axis=1)
        return cls(starts, stops)
