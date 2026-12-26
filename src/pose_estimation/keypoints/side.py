from __future__ import annotations

from enum import Enum


class Side(Enum):
    """
    Body side of a keypoint, body part or skeleton edge, from the subject's own perspective.

    "Left" is the subject's left, as in COCO: on a person facing the camera, left keypoints appear on the right of
    the image.

    Attributes
    ----------
    LEFT : str
        The subject's left side.
    RIGHT : str
        The subject's right side.
    CENTER : str
        On the midline, or without a side, such as the nose or the keypoints of a standalone hand.
    """

    LEFT = "left"
    RIGHT = "right"
    CENTER = "center"

    @property
    def mirrored(self) -> Side:
        """
        Side after a left-right mirror.

        Returns
        -------
        Side
            ``RIGHT`` for ``LEFT``, ``LEFT`` for ``RIGHT``, and ``CENTER`` for ``CENTER``.
        """
        match self:
            case Side.LEFT:
                return Side.RIGHT
            case Side.RIGHT:
                return Side.LEFT
            case Side.CENTER:
                return Side.CENTER

    @property
    def is_lateral(self) -> bool:
        """
        Whether the side is left or right rather than the midline.

        Returns
        -------
        bool
            True for ``LEFT`` and ``RIGHT``.
        """
        return self is not Side.CENTER
