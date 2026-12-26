from __future__ import annotations

from enum import IntEnum

from ..body_part import BodyPart
from ..edge import Edge
from ..group import KeypointGroup
from ..layout import KeypointLayout


class HalpeKeypoint(IntEnum):
    """
    Halpe body keypoints: COCO's 17, then head top, neck, mid-hip and the feet.

    The foot keypoints alternate left and right (big toes, small toes, heels), unlike COCO-WholeBody, which lists
    the left foot before the right.
    """

    NOSE = 0
    LEFT_EYE = 1
    RIGHT_EYE = 2
    LEFT_EAR = 3
    RIGHT_EAR = 4
    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_ELBOW = 7
    RIGHT_ELBOW = 8
    LEFT_WRIST = 9
    RIGHT_WRIST = 10
    LEFT_HIP = 11
    RIGHT_HIP = 12
    LEFT_KNEE = 13
    RIGHT_KNEE = 14
    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16
    HEAD = 17
    NECK = 18
    HIP = 19
    LEFT_BIG_TOE = 20
    RIGHT_BIG_TOE = 21
    LEFT_SMALL_TOE = 22
    RIGHT_SMALL_TOE = 23
    LEFT_HEEL = 24
    RIGHT_HEEL = 25


# fmt: off
_OKS_SIGMAS: tuple[float, ...] = (
    0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062,
    0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089, 0.026, 0.026, 0.066,
    0.079, 0.079, 0.079, 0.079, 0.079, 0.079,
)
# fmt: on

HALPE_26: KeypointLayout = KeypointLayout(
    name="halpe_26",
    keypoint_type=HalpeKeypoint,
    edges=(
        Edge(HalpeKeypoint.LEFT_ANKLE, HalpeKeypoint.LEFT_KNEE),
        Edge(HalpeKeypoint.LEFT_KNEE, HalpeKeypoint.LEFT_HIP),
        Edge(HalpeKeypoint.LEFT_HIP, HalpeKeypoint.HIP),
        Edge(HalpeKeypoint.RIGHT_ANKLE, HalpeKeypoint.RIGHT_KNEE),
        Edge(HalpeKeypoint.RIGHT_KNEE, HalpeKeypoint.RIGHT_HIP),
        Edge(HalpeKeypoint.RIGHT_HIP, HalpeKeypoint.HIP),
        Edge(HalpeKeypoint.HEAD, HalpeKeypoint.NECK),
        Edge(HalpeKeypoint.NECK, HalpeKeypoint.HIP),
        Edge(HalpeKeypoint.NECK, HalpeKeypoint.LEFT_SHOULDER),
        Edge(HalpeKeypoint.LEFT_SHOULDER, HalpeKeypoint.LEFT_ELBOW),
        Edge(HalpeKeypoint.LEFT_ELBOW, HalpeKeypoint.LEFT_WRIST),
        Edge(HalpeKeypoint.NECK, HalpeKeypoint.RIGHT_SHOULDER),
        Edge(HalpeKeypoint.RIGHT_SHOULDER, HalpeKeypoint.RIGHT_ELBOW),
        Edge(HalpeKeypoint.RIGHT_ELBOW, HalpeKeypoint.RIGHT_WRIST),
        Edge(HalpeKeypoint.LEFT_EYE, HalpeKeypoint.RIGHT_EYE),
        Edge(HalpeKeypoint.NOSE, HalpeKeypoint.LEFT_EYE),
        Edge(HalpeKeypoint.NOSE, HalpeKeypoint.RIGHT_EYE),
        Edge(HalpeKeypoint.LEFT_EYE, HalpeKeypoint.LEFT_EAR),
        Edge(HalpeKeypoint.RIGHT_EYE, HalpeKeypoint.RIGHT_EAR),
        Edge(HalpeKeypoint.LEFT_EAR, HalpeKeypoint.LEFT_SHOULDER),
        Edge(HalpeKeypoint.RIGHT_EAR, HalpeKeypoint.RIGHT_SHOULDER),
        Edge(HalpeKeypoint.LEFT_ANKLE, HalpeKeypoint.LEFT_BIG_TOE),
        Edge(HalpeKeypoint.LEFT_ANKLE, HalpeKeypoint.LEFT_SMALL_TOE),
        Edge(HalpeKeypoint.LEFT_ANKLE, HalpeKeypoint.LEFT_HEEL),
        Edge(HalpeKeypoint.RIGHT_ANKLE, HalpeKeypoint.RIGHT_BIG_TOE),
        Edge(HalpeKeypoint.RIGHT_ANKLE, HalpeKeypoint.RIGHT_SMALL_TOE),
        Edge(HalpeKeypoint.RIGHT_ANKLE, HalpeKeypoint.RIGHT_HEEL),
    ),
    groups={
        BodyPart.BODY: KeypointGroup(subparts=(BodyPart.UPPER_BODY, BodyPart.LOWER_BODY, BodyPart.TORSO)),
        BodyPart.UPPER_BODY: KeypointGroup(keypoints=(HalpeKeypoint.NECK,), subparts=(BodyPart.HEAD, BodyPart.ARMS)),
        BodyPart.LOWER_BODY: KeypointGroup(keypoints=(HalpeKeypoint.HIP,), subparts=(BodyPart.LEGS, BodyPart.FEET)),
        BodyPart.HEAD: KeypointGroup(
            keypoints=(
                HalpeKeypoint.NOSE,
                HalpeKeypoint.LEFT_EYE,
                HalpeKeypoint.RIGHT_EYE,
                HalpeKeypoint.LEFT_EAR,
                HalpeKeypoint.RIGHT_EAR,
                HalpeKeypoint.HEAD,
            )
        ),
        BodyPart.TORSO: KeypointGroup(
            keypoints=(
                HalpeKeypoint.NECK,
                HalpeKeypoint.LEFT_SHOULDER,
                HalpeKeypoint.RIGHT_SHOULDER,
                HalpeKeypoint.HIP,
                HalpeKeypoint.LEFT_HIP,
                HalpeKeypoint.RIGHT_HIP,
            )
        ),
        BodyPart.ARMS: KeypointGroup(subparts=(BodyPart.LEFT_ARM, BodyPart.RIGHT_ARM)),
        BodyPart.LEFT_ARM: KeypointGroup(
            keypoints=(HalpeKeypoint.LEFT_SHOULDER, HalpeKeypoint.LEFT_ELBOW, HalpeKeypoint.LEFT_WRIST)
        ),
        BodyPart.RIGHT_ARM: KeypointGroup(
            keypoints=(HalpeKeypoint.RIGHT_SHOULDER, HalpeKeypoint.RIGHT_ELBOW, HalpeKeypoint.RIGHT_WRIST)
        ),
        BodyPart.LEGS: KeypointGroup(subparts=(BodyPart.LEFT_LEG, BodyPart.RIGHT_LEG)),
        BodyPart.LEFT_LEG: KeypointGroup(
            keypoints=(HalpeKeypoint.LEFT_HIP, HalpeKeypoint.LEFT_KNEE, HalpeKeypoint.LEFT_ANKLE)
        ),
        BodyPart.RIGHT_LEG: KeypointGroup(
            keypoints=(HalpeKeypoint.RIGHT_HIP, HalpeKeypoint.RIGHT_KNEE, HalpeKeypoint.RIGHT_ANKLE)
        ),
        BodyPart.FEET: KeypointGroup(subparts=(BodyPart.LEFT_FOOT, BodyPart.RIGHT_FOOT)),
        BodyPart.LEFT_FOOT: KeypointGroup(
            keypoints=(HalpeKeypoint.LEFT_BIG_TOE, HalpeKeypoint.LEFT_SMALL_TOE, HalpeKeypoint.LEFT_HEEL)
        ),
        BodyPart.RIGHT_FOOT: KeypointGroup(
            keypoints=(HalpeKeypoint.RIGHT_BIG_TOE, HalpeKeypoint.RIGHT_SMALL_TOE, HalpeKeypoint.RIGHT_HEEL)
        ),
    },
    oks_sigmas=_OKS_SIGMAS,
    reference="mmpose configs/_base_/datasets/halpe26.py (keypoint order, skeleton_info, sigmas)",
)
