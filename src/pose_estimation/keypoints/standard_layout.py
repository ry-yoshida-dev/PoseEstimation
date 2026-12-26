from __future__ import annotations

from enum import Enum

from .layout import KeypointLayout
from .layouts import (
    COCO_17,
    COCO_WHOLEBODY_133,
    FACE_68,
    HALPE_26,
    HAND_21,
    HUMAN36M_17,
    MPII_16,
    OPENPOSE_BODY_25,
)


class StandardLayout(Enum):
    """
    The keypoint formats of this package by name, for choosing one in the settings of an estimator.

    Each value equals the ``name`` of its layout, so ``StandardLayout("coco_17").layout is COCO_17``.

    Attributes
    ----------
    COCO_17 : str
        COCO body, 17 keypoints.
    COCO_WHOLEBODY_133 : str
        COCO-WholeBody: body, feet, face and both hands, 133 keypoints.
    HALPE_26 : str
        Halpe body with head, neck, hip and feet, 26 keypoints.
    MPII_16 : str
        MPII Human Pose, 16 keypoints.
    HUMAN36M_17 : str
        Human3.6M skeleton used by 3D lifters, 17 keypoints.
    OPENPOSE_BODY_25 : str
        OpenPose BODY_25, 25 keypoints.
    HAND_21 : str
        One hand, 21 keypoints.
    FACE_68 : str
        68 facial landmarks.
    """

    COCO_17 = "coco_17"
    COCO_WHOLEBODY_133 = "coco_wholebody_133"
    HALPE_26 = "halpe_26"
    MPII_16 = "mpii_16"
    HUMAN36M_17 = "human36m_17"
    OPENPOSE_BODY_25 = "openpose_body_25"
    HAND_21 = "hand_21"
    FACE_68 = "face_68"

    @property
    def layout(self) -> KeypointLayout:
        """
        The layout object.

        Returns
        -------
        KeypointLayout
            The single layout of this format.
        """
        match self:
            case StandardLayout.COCO_17:
                return COCO_17
            case StandardLayout.COCO_WHOLEBODY_133:
                return COCO_WHOLEBODY_133
            case StandardLayout.HALPE_26:
                return HALPE_26
            case StandardLayout.MPII_16:
                return MPII_16
            case StandardLayout.HUMAN36M_17:
                return HUMAN36M_17
            case StandardLayout.OPENPOSE_BODY_25:
                return OPENPOSE_BODY_25
            case StandardLayout.HAND_21:
                return HAND_21
            case StandardLayout.FACE_68:
                return FACE_68
