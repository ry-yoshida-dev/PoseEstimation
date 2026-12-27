from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray


@dataclass(frozen=True)
class ConfidenceOpacity:
    """
    How visibly the visualizer draws a keypoint of a given score: uncertain ones fade, hopeless ones are hidden.

    Keypoints scoring below ``visibility_threshold`` are hidden together with their edges. Above it, the opacity
    rises linearly from ``minimum_opacity`` to 1 at ``opaque_score``, rounded to ``levels`` steps: each step is
    drawn as one translucent layer, so a few steps keep drawing fast while uncertain joints still fade. An edge
    takes the lower opacity of its keypoints.

    Attributes
    ----------
    visibility_threshold : float
        Lowest score that is drawn.
    opaque_score : float
        Lowest score drawn fully opaque.
    minimum_opacity : float
        Opacity of a keypoint scoring exactly ``visibility_threshold``; 1 disables fading.
    levels : int
        Number of distinct opacities from ``minimum_opacity`` to 1.

    Raises
    ------
    ValueError
        If the scores are not finite or out of order, ``minimum_opacity`` is not in ``(0, 1]`` or ``levels`` is
        below 2.
    """

    visibility_threshold: float = 0.3
    opaque_score: float = 0.7
    minimum_opacity: float = 0.35
    levels: int = 4

    def __post_init__(self) -> None:
        if not (
            math.isfinite(self.visibility_threshold)
            and math.isfinite(self.opaque_score)
            and self.visibility_threshold <= self.opaque_score
        ):
            raise ValueError(
                "visibility_threshold and opaque_score must be finite and in order. got "
                + f"{self.visibility_threshold}, {self.opaque_score}"
            )
        if not 0.0 < self.minimum_opacity <= 1.0:
            raise ValueError(f"minimum_opacity must be in (0, 1]. got {self.minimum_opacity}")
        if self.levels < 2:
            raise ValueError(f"levels must be at least 2. got {self.levels}")

    def opacities(self, scores: FloatArray, is_valid: BoolArray) -> FloatArray:
        """
        Compute the opacity of every keypoint.

        Parameters
        ----------
        scores : FloatArray
            Keypoint scores, any shape.
        is_valid : BoolArray
            Whether each keypoint's location is known, the shape of ``scores``.

        Returns
        -------
        FloatArray
            Opacities in ``[minimum_opacity, 1]`` for drawn keypoints and 0 for hidden ones.
        """
        is_drawn: BoolArray = is_valid & (np.nan_to_num(scores, nan=-np.inf) >= self.visibility_threshold)
        span: float = self.opaque_score - self.visibility_threshold
        progress: FloatArray = (
            np.ones(scores.shape)
            if span == 0.0
            else np.clip((np.nan_to_num(scores) - self.visibility_threshold) / span, 0.0, 1.0)
        )
        steps: FloatArray = np.round(progress * (self.levels - 1)) / (self.levels - 1)
        return np.where(is_drawn, self.minimum_opacity + (1.0 - self.minimum_opacity) * steps, 0.0)
