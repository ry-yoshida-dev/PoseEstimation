from __future__ import annotations

from enum import IntEnum

from ..body_part import BodyPart
from ..edge import Edge
from ..group import KeypointGroup
from ..layout import KeypointLayout


class MpiiKeypoint(IntEnum):
    """
    MPII Human Pose keypoints; the value is the MPII joint id.
    """

    RIGHT_ANKLE = 0
    RIGHT_KNEE = 1
    RIGHT_HIP = 2
    LEFT_HIP = 3
    LEFT_KNEE = 4
    LEFT_ANKLE = 5
    PELVIS = 6
    THORAX = 7
    UPPER_NECK = 8
    HEAD_TOP = 9
    RIGHT_WRIST = 10
    RIGHT_ELBOW = 11
    RIGHT_SHOULDER = 12
    LEFT_SHOULDER = 13
    LEFT_ELBOW = 14
    LEFT_WRIST = 15


# fmt: off
_OKS_SIGMAS: tuple[float, ...] = (
    0.089, 0.083, 0.107, 0.107, 0.083, 0.089, 0.026, 0.026, 0.026, 0.026,
    0.062, 0.072, 0.179, 0.179, 0.072, 0.062,
)
# fmt: on

MPII_16: KeypointLayout = KeypointLayout(
    name="mpii_16",
    keypoint_type=MpiiKeypoint,
    edges=(
        Edge(MpiiKeypoint.RIGHT_ANKLE, MpiiKeypoint.RIGHT_KNEE),
        Edge(MpiiKeypoint.RIGHT_KNEE, MpiiKeypoint.RIGHT_HIP),
        Edge(MpiiKeypoint.RIGHT_HIP, MpiiKeypoint.PELVIS),
        Edge(MpiiKeypoint.PELVIS, MpiiKeypoint.LEFT_HIP),
        Edge(MpiiKeypoint.LEFT_HIP, MpiiKeypoint.LEFT_KNEE),
        Edge(MpiiKeypoint.LEFT_KNEE, MpiiKeypoint.LEFT_ANKLE),
        Edge(MpiiKeypoint.PELVIS, MpiiKeypoint.THORAX),
        Edge(MpiiKeypoint.THORAX, MpiiKeypoint.UPPER_NECK),
        Edge(MpiiKeypoint.UPPER_NECK, MpiiKeypoint.HEAD_TOP),
        Edge(MpiiKeypoint.UPPER_NECK, MpiiKeypoint.RIGHT_SHOULDER),
        Edge(MpiiKeypoint.RIGHT_SHOULDER, MpiiKeypoint.RIGHT_ELBOW),
        Edge(MpiiKeypoint.RIGHT_ELBOW, MpiiKeypoint.RIGHT_WRIST),
        Edge(MpiiKeypoint.UPPER_NECK, MpiiKeypoint.LEFT_SHOULDER),
        Edge(MpiiKeypoint.LEFT_SHOULDER, MpiiKeypoint.LEFT_ELBOW),
        Edge(MpiiKeypoint.LEFT_ELBOW, MpiiKeypoint.LEFT_WRIST),
    ),
    groups={
        BodyPart.BODY: KeypointGroup(subparts=(BodyPart.UPPER_BODY, BodyPart.LOWER_BODY, BodyPart.TORSO)),
        BodyPart.UPPER_BODY: KeypointGroup(keypoints=(MpiiKeypoint.THORAX,), subparts=(BodyPart.HEAD, BodyPart.ARMS)),
        BodyPart.LOWER_BODY: KeypointGroup(keypoints=(MpiiKeypoint.PELVIS,), subparts=(BodyPart.LEGS,)),
        BodyPart.HEAD: KeypointGroup(keypoints=(MpiiKeypoint.UPPER_NECK, MpiiKeypoint.HEAD_TOP)),
        BodyPart.TORSO: KeypointGroup(
            keypoints=(
                MpiiKeypoint.THORAX,
                MpiiKeypoint.LEFT_SHOULDER,
                MpiiKeypoint.RIGHT_SHOULDER,
                MpiiKeypoint.PELVIS,
                MpiiKeypoint.LEFT_HIP,
                MpiiKeypoint.RIGHT_HIP,
            )
        ),
        BodyPart.ARMS: KeypointGroup(subparts=(BodyPart.LEFT_ARM, BodyPart.RIGHT_ARM)),
        BodyPart.LEFT_ARM: KeypointGroup(
            keypoints=(MpiiKeypoint.LEFT_SHOULDER, MpiiKeypoint.LEFT_ELBOW, MpiiKeypoint.LEFT_WRIST)
        ),
        BodyPart.RIGHT_ARM: KeypointGroup(
            keypoints=(MpiiKeypoint.RIGHT_SHOULDER, MpiiKeypoint.RIGHT_ELBOW, MpiiKeypoint.RIGHT_WRIST)
        ),
        BodyPart.LEGS: KeypointGroup(subparts=(BodyPart.LEFT_LEG, BodyPart.RIGHT_LEG)),
        BodyPart.LEFT_LEG: KeypointGroup(
            keypoints=(MpiiKeypoint.LEFT_HIP, MpiiKeypoint.LEFT_KNEE, MpiiKeypoint.LEFT_ANKLE)
        ),
        BodyPart.RIGHT_LEG: KeypointGroup(
            keypoints=(MpiiKeypoint.RIGHT_HIP, MpiiKeypoint.RIGHT_KNEE, MpiiKeypoint.RIGHT_ANKLE)
        ),
    },
    # mmpose ships these for OKS-based tooling; MPII itself is evaluated with PCKh, not OKS.
    oks_sigmas=_OKS_SIGMAS,
    reference="mmpose configs/_base_/datasets/mpii.py (keypoint order, skeleton_info, sigmas)",
)
