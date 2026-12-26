from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


@dataclass(frozen=True)
class DerivedKeypoint:
    """
    Computes one keypoint for ``LayoutConversion`` from another format, such as the pelvis from both hips.

    The target is the average of the sources: one source copies it, two give their midpoint (pelvis from the hips), in
    any coordinate frame.

    Parameters
    ----------
    target : IntEnum
        Keypoint of the target layout.
    sources : tuple[IntEnum, ...]
        Keypoints of the source layout.
    is_approximate : bool
        Whether the rule only stands in for a keypoint the source cannot express, such as the Human3.6M head top
        taken from the eyes. Conversions apply such rules only on request.

    Raises
    ------
    ValueError
        If there are no sources or a source repeats.
    """

    target: IntEnum
    sources: tuple[IntEnum, ...]
    is_approximate: bool = False

    def __post_init__(self) -> None:
        if not self.sources:
            raise ValueError(f"Derived keypoint {self.target!r} needs at least one source.")
        if len(set(self.sources)) != len(self.sources):
            raise ValueError(f"Derived keypoint {self.target!r} lists a source twice: {self.sources}.")
