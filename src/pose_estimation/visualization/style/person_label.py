from __future__ import annotations

import math
from enum import Enum


class PersonLabel(Enum):
    """
    Text the visualizer writes next to each person's box.

    Attributes
    ----------
    NONE : str
        No label.
    TRACK_ID : str
        The track id, as ``#7``.
    SCORE : str
        The person score with two decimals, as ``0.92``.
    TRACK_ID_AND_SCORE : str
        Both, as ``#7 0.92``.
    """

    NONE = "none"
    TRACK_ID = "track_id"
    SCORE = "score"
    TRACK_ID_AND_SCORE = "track_id_and_score"

    def text(self, track_id: int | None, score: float | None) -> str:
        """
        Compose the label of one person.

        Parameters
        ----------
        track_id : int | None
            Track id, or None when unknown.
        score : float | None
            Person score, or None or NaN when unknown.

        Returns
        -------
        str
            The label; parts that are unknown are left out, so it may be empty.
        """
        identity: str = "" if track_id is None else f"#{track_id}"
        confidence: str = "" if score is None or math.isnan(score) else f"{score:.2f}"
        match self:
            case PersonLabel.NONE:
                return ""
            case PersonLabel.TRACK_ID:
                return identity
            case PersonLabel.SCORE:
                return confidence
            case PersonLabel.TRACK_ID_AND_SCORE:
                return " ".join(part for part in (identity, confidence) if part)
