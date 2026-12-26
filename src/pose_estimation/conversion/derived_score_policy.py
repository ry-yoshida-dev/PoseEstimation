from __future__ import annotations

from enum import Enum

import numpy as np
from array_type import BoolArray, FloatArray


class DerivedScorePolicy(Enum):
    """
    How the score of a converted keypoint follows from the scores of its sources.

    A copied keypoint keeps its score under every policy; they differ for derived keypoints such as the pelvis.

    Attributes
    ----------
    MINIMUM : str
        The lowest source score: a derived keypoint is no more certain than its weakest source.
    WEIGHTED_MEAN : str
        The source scores averaged with the derivation weights.
    PRODUCT : str
        The product of the source scores, as if the sources were independent.
    """

    MINIMUM = "minimum"
    WEIGHTED_MEAN = "weighted_mean"
    PRODUCT = "product"

    def combine(self, scores: FloatArray, is_required: BoolArray, weights: FloatArray) -> FloatArray:
        """
        Combine source scores for every target keypoint.

        Parameters
        ----------
        scores : FloatArray
            Source scores, shape (N, Ks), finite.
        is_required : BoolArray
            Whether each target uses each source, shape (Kt, Ks).
        weights : FloatArray
            Derivation weights, shape (Kt, Ks), zero where not required.

        Returns
        -------
        FloatArray
            Target scores, shape (N, Kt); 0 for targets without sources.
        """
        is_derived: BoolArray = is_required.any(axis=1)
        source_scores: FloatArray = scores[:, np.newaxis, :]
        combined: FloatArray
        match self:
            case DerivedScorePolicy.MINIMUM:
                combined = np.where(is_required, source_scores, np.inf).min(axis=2)
            case DerivedScorePolicy.WEIGHTED_MEAN:
                combined = scores @ weights.T
            case DerivedScorePolicy.PRODUCT:
                combined = np.where(is_required, source_scores, 1.0).prod(axis=2)
        return np.where(is_derived, combined, 0.0)
