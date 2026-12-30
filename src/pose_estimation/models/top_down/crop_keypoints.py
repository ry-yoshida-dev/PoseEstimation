from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class CropKeypoints:
    """
    Keypoints within person crops, which the decoders return and the top-down estimator maps to the images.

    Attributes
    ----------
    fractions : torch.Tensor
        Floating-point positions of shape (N, K, 2), as fractions of each region's width and height from its top-left
        corner; ``CropRegions.fractions_to_image`` maps them to image pixels.
    scores : torch.Tensor
        Confidence of shape (N, K).
    is_valid : torch.Tensor
        Boolean of shape (N, K): whether a keypoint was located, i.e. its score is positive, as mmpose and
        transformers mark the others with coordinates of -1.
    relative_depths : torch.Tensor | None
        Floating-point distance of shape (N, K) by which each keypoint lies behind the midpoint of the hips, in meters;
        None when the model estimates none.

    Raises
    ------
    ValueError
        If the shapes disagree or ``is_valid`` is not boolean.
    """

    fractions: torch.Tensor
    scores: torch.Tensor
    is_valid: torch.Tensor
    relative_depths: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.fractions.ndim != 3 or self.fractions.shape[2] != 2:
            raise ValueError(f"fractions must have shape (N, K, 2). got {tuple(self.fractions.shape)}")
        expected: tuple[int, int] = (int(self.fractions.shape[0]), int(self.fractions.shape[1]))
        if tuple(self.scores.shape) != expected or tuple(self.is_valid.shape) != expected:
            raise ValueError(f"scores and is_valid must have shape {expected}.")
        if self.relative_depths is not None and tuple(self.relative_depths.shape) != expected:
            raise ValueError(f"relative_depths must have shape {expected}. got {tuple(self.relative_depths.shape)}")
        if self.is_valid.dtype != torch.bool:
            raise ValueError(f"is_valid must be boolean. got {self.is_valid.dtype}")
