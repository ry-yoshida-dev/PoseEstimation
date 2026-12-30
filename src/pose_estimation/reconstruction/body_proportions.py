from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import FloatArray, IndexArray

from ..keypoints import KeypointLayout


@dataclass(frozen=True, kw_only=True)
class BodyProportions:
    """
    Lengths of the limbs and the torso of a person, from which the reconstructor tells the scale of a pose.

    The proportions are those of Drillis and Contini (1966) as printed in Winter, "Biomechanics and Motor Control of
    Human Movement", figure 4.1; ``torso`` follows from its heights and half widths of the shoulders and the hips.

    Attributes
    ----------
    stature : float
        Body height in meters.
    upper_arm : float
        Shoulder to elbow, as a fraction of the stature.
    forearm : float
        Elbow to wrist.
    torso : float
        Shoulder to hip of the same side.
    thigh : float
        Hip to knee.
    shank : float
        Knee to ankle.

    Raises
    ------
    ValueError
        If a length is not positive and finite.
    """

    stature: float = 1.7
    upper_arm: float = 0.186
    forearm: float = 0.146
    torso: float = 0.29
    thigh: float = 0.245
    shank: float = 0.246

    def __post_init__(self) -> None:
        values: tuple[float, ...] = (
            self.stature,
            self.upper_arm,
            self.forearm,
            self.torso,
            self.thigh,
            self.shank,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in values):
            raise ValueError(f"body proportions must be positive and finite. got {self}")

    def segments(self, layout: KeypointLayout) -> tuple[IndexArray, FloatArray]:
        """
        Find the limbs and the sides of the torso in a layout.

        Parameters
        ----------
        layout : KeypointLayout
            Layout with shoulders, elbows, wrists, hips, knees and ankles.

        Returns
        -------
        tuple[IndexArray, FloatArray]
            Keypoints at both ends of every segment, shape (S, 2), and its length in meters, shape (S,).

        Raises
        ------
        ValueError
            If the layout lacks one of the keypoints.
        """
        fractions: dict[tuple[str, str], float] = {
            ("shoulder", "elbow"): self.upper_arm,
            ("elbow", "wrist"): self.forearm,
            ("shoulder", "hip"): self.torso,
            ("hip", "knee"): self.thigh,
            ("knee", "ankle"): self.shank,
        }
        index_by_name: dict[str, int] = {name.lower(): index for index, name in enumerate(layout.names)}
        ends: list[tuple[str, str]] = [
            (f"{side}_{start}", f"{side}_{end}") for side in ("left", "right") for start, end in fractions
        ]
        missing: list[str] = sorted({name for pair in ends for name in pair} - index_by_name.keys())
        if missing:
            raise ValueError(f"the size of a person follows from its limbs, but {layout.name} lacks {missing}.")
        return (
            np.array([[index_by_name[start], index_by_name[end]] for start, end in ends], dtype=np.intp),
            np.array([*fractions.values()] * 2, dtype=np.float64) * self.stature,
        )
