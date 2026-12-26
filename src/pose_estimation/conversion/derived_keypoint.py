from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum


@dataclass(frozen=True)
class DerivedKeypoint:
    """
    How one keypoint of a target layout is computed from keypoints of a source layout.

    The target is a weighted average of the sources: one source copies it, two equally weighted sources give their
    midpoint (pelvis from the hips). Weights sum to one, so the rule holds in any coordinate frame.

    Parameters
    ----------
    target : IntEnum
        Keypoint of the target layout.
    sources : tuple[IntEnum, ...]
        Keypoints of the source layout.
    weights : tuple[float, ...] | None
        Weight of each source, summing to one; None for equal weights.
    is_approximate : bool
        Whether the rule only stands in for a keypoint the source cannot express, such as the Human3.6M head top
        taken from the eyes. Conversions apply such rules only on request.

    Raises
    ------
    ValueError
        If there are no sources, a source repeats, or the weights are not positive and summing to one.
    """

    target: IntEnum
    sources: tuple[IntEnum, ...]
    weights: tuple[float, ...] | None = None
    is_approximate: bool = False

    def __post_init__(self) -> None:
        if not self.sources:
            raise ValueError(f"Derived keypoint {self.target!r} needs at least one source.")
        if len(set(self.sources)) != len(self.sources):
            raise ValueError(f"Derived keypoint {self.target!r} lists a source twice: {self.sources}.")
        if self.weights is None:
            return
        if len(self.weights) != len(self.sources):
            raise ValueError(
                f"Derived keypoint {self.target!r} has {len(self.sources)} sources but {len(self.weights)} weights."
            )
        if not all(math.isfinite(weight) and weight > 0 for weight in self.weights):
            raise ValueError(f"Weights of derived keypoint {self.target!r} must be positive, got {self.weights}.")
        if not math.isclose(math.fsum(self.weights), 1.0, abs_tol=1e-9):
            raise ValueError(f"Weights of derived keypoint {self.target!r} must sum to one, got {self.weights}.")

    @property
    def resolved_weights(self) -> tuple[float, ...]:
        """
        Weight of each source, with equal weights filled in.

        Returns
        -------
        tuple[float, ...]
            One weight per source.
        """
        if self.weights is None:
            return tuple(1.0 / len(self.sources) for _ in self.sources)
        return self.weights
