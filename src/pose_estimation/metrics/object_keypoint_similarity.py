from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray

from ..poses import ImageCoordinateSpace, PoseBatch


@dataclass(frozen=True)
class ObjectKeypointSimilarity:
    """
    COCO Object Keypoint Similarity (OKS) between predicted and reference 2D poses.

    For a prediction and a reference with labeled keypoints, OKS averages ``exp(-d² / (2 s² (2σ)²))`` over the
    reference's valid keypoints, where ``d`` is the keypoint distance, ``s²`` the reference's area and ``σ`` the
    layout's per-keypoint sigma. This follows ``pycocotools`` ``COCOeval.computeOks`` exactly, including its rule
    for references without labeled keypoints: the distance is then measured to the reference box enlarged by its
    own size on every side, averaged over all keypoints. Invalid predicted keypoints contribute zero.

    Parameters
    ----------
    area_epsilon : float
        Added to every area to avoid division by zero, ``np.spacing(1)`` as in pycocotools.

    Raises
    ------
    ValueError
        If ``area_epsilon`` is negative.
    """

    area_epsilon: float = float(np.spacing(1))

    def __post_init__(self) -> None:
        if not self.area_epsilon >= 0:
            raise ValueError(f"The area epsilon must be non-negative, got {self.area_epsilon}.")

    def compute(
        self,
        predictions: PoseBatch[ImageCoordinateSpace],
        references: PoseBatch[ImageCoordinateSpace],
        areas: FloatArray | None = None,
    ) -> FloatArray:
        """
        OKS of every prediction against every reference.

        Parameters
        ----------
        predictions : PoseBatch[ImageCoordinateSpace]
            P predicted poses.
        references : PoseBatch[ImageCoordinateSpace]
            G reference poses in the same layout; ``is_valid`` marks labeled keypoints (COCO visibility > 0).
        areas : FloatArray | None
            Reference areas in square pixels, shape (G,), such as COCO's segmentation areas; by default the
            areas of the reference boxes.

        Returns
        -------
        FloatArray
            Shape (P, G), in [0, 1]. NaN for a reference without labeled keypoints and without a box, for which OKS
            is undefined.

        Raises
        ------
        ValueError
            If the layouts differ or have no sigmas, or areas are missing, malformed or negative.
        """
        if predictions.layout is not references.layout:
            raise ValueError(
                f"Predictions use layout {predictions.layout.name!r}, references {references.layout.name!r}."
            )
        if references.layout.oks_sigmas is None:
            raise ValueError(f"Layout {references.layout.name!r} defines no OKS sigmas.")
        reference_areas: FloatArray = self._resolve_areas(references, areas)
        variances: FloatArray = (2.0 * np.asarray(references.layout.oks_sigmas)) ** 2
        scale: FloatArray = 2.0 * variances[np.newaxis, :] * (reference_areas[:, np.newaxis] + self.area_epsilon)
        predicted: FloatArray = predictions.coordinates[:, np.newaxis, :, :]
        squared_distances: FloatArray = np.sum((predicted - references.coordinates[np.newaxis]) ** 2, axis=-1)
        if references.boxes is not None:
            unlabeled: FloatArray = self._squared_distances_to_enlarged_boxes(predictions, references.boxes)
            is_labeled: BoolArray = references.is_valid.any(axis=1)
            squared_distances = np.where(is_labeled[np.newaxis, :, np.newaxis], squared_distances, unlabeled)
        similarities: FloatArray = np.exp(-squared_distances / scale[np.newaxis])
        similarities = np.where(predictions.is_valid[:, np.newaxis, :], similarities, 0.0)
        return self._average(similarities, references)

    @staticmethod
    def _resolve_areas(references: PoseBatch[ImageCoordinateSpace], areas: FloatArray | None) -> FloatArray:
        if areas is None:
            if references.boxes is None:
                raise ValueError("Without areas, OKS needs reference boxes to take areas from.")
            boxes: FloatArray = references.boxes
            return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        if areas.shape != (len(references),):
            raise ValueError(f"Areas must have shape ({len(references)},), got {areas.shape}.")
        if not np.all(areas >= 0):
            raise ValueError("Areas must be non-negative.")
        return areas

    @staticmethod
    def _squared_distances_to_enlarged_boxes(
        predictions: PoseBatch[ImageCoordinateSpace], boxes: FloatArray
    ) -> FloatArray:
        widths: FloatArray = boxes[:, 2] - boxes[:, 0]
        heights: FloatArray = boxes[:, 3] - boxes[:, 1]
        lower: FloatArray = np.stack([boxes[:, 0] - widths, boxes[:, 1] - heights], axis=-1)
        upper: FloatArray = np.stack([boxes[:, 2] + widths, boxes[:, 3] + heights], axis=-1)
        predicted: FloatArray = predictions.coordinates[:, np.newaxis, :, :]
        below: FloatArray = np.maximum(0.0, lower[np.newaxis, :, np.newaxis, :] - predicted)
        above: FloatArray = np.maximum(0.0, predicted - upper[np.newaxis, :, np.newaxis, :])
        return np.sum((below + above) ** 2, axis=-1)

    @staticmethod
    def _average(similarities: FloatArray, references: PoseBatch[ImageCoordinateSpace]) -> FloatArray:
        labeled_counts: FloatArray = references.is_valid.sum(axis=1).astype(np.float64)
        labeled_sum: FloatArray = np.sum(np.where(references.is_valid[np.newaxis], similarities, 0.0), axis=-1)
        labeled_mean: FloatArray = labeled_sum / np.maximum(labeled_counts, 1.0)[np.newaxis]
        if references.boxes is None:
            unlabeled_mean: FloatArray = np.full_like(labeled_mean, np.nan)
        else:
            unlabeled_mean = similarities.mean(axis=-1)
        return np.where(labeled_counts[np.newaxis] > 0, labeled_mean, unlabeled_mean)
