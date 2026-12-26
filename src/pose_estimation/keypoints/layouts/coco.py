from __future__ import annotations

from enum import IntEnum

from ..body_part import BodyPart
from ..edge import Edge
from ..group import KeypointGroup
from ..layout import KeypointLayout


class CocoKeypoint(IntEnum):
    """
    COCO body keypoints; the value is the index in COCO keypoint arrays.

    Sides are the subject's own, so ``LEFT_WRIST`` is the person's left wrist.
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


# fmt: off
_OKS_SIGMAS: tuple[float, ...] = (
    0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062,
    0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089,
)
# fmt: on

COCO_17: KeypointLayout = KeypointLayout(
    name="coco_17",
    keypoint_type=CocoKeypoint,
    edges=(
        Edge(CocoKeypoint.LEFT_ANKLE, CocoKeypoint.LEFT_KNEE),
        Edge(CocoKeypoint.LEFT_KNEE, CocoKeypoint.LEFT_HIP),
        Edge(CocoKeypoint.RIGHT_ANKLE, CocoKeypoint.RIGHT_KNEE),
        Edge(CocoKeypoint.RIGHT_KNEE, CocoKeypoint.RIGHT_HIP),
        Edge(CocoKeypoint.LEFT_HIP, CocoKeypoint.RIGHT_HIP),
        Edge(CocoKeypoint.LEFT_SHOULDER, CocoKeypoint.LEFT_HIP),
        Edge(CocoKeypoint.RIGHT_SHOULDER, CocoKeypoint.RIGHT_HIP),
        Edge(CocoKeypoint.LEFT_SHOULDER, CocoKeypoint.RIGHT_SHOULDER),
        Edge(CocoKeypoint.LEFT_SHOULDER, CocoKeypoint.LEFT_ELBOW),
        Edge(CocoKeypoint.RIGHT_SHOULDER, CocoKeypoint.RIGHT_ELBOW),
        Edge(CocoKeypoint.LEFT_ELBOW, CocoKeypoint.LEFT_WRIST),
        Edge(CocoKeypoint.RIGHT_ELBOW, CocoKeypoint.RIGHT_WRIST),
        Edge(CocoKeypoint.LEFT_EYE, CocoKeypoint.RIGHT_EYE),
        Edge(CocoKeypoint.NOSE, CocoKeypoint.LEFT_EYE),
        Edge(CocoKeypoint.NOSE, CocoKeypoint.RIGHT_EYE),
        Edge(CocoKeypoint.LEFT_EYE, CocoKeypoint.LEFT_EAR),
        Edge(CocoKeypoint.RIGHT_EYE, CocoKeypoint.RIGHT_EAR),
        Edge(CocoKeypoint.LEFT_EAR, CocoKeypoint.LEFT_SHOULDER),
        Edge(CocoKeypoint.RIGHT_EAR, CocoKeypoint.RIGHT_SHOULDER),
    ),
    groups={
        BodyPart.BODY: KeypointGroup(subparts=(BodyPart.UPPER_BODY, BodyPart.LOWER_BODY, BodyPart.TORSO)),
        BodyPart.UPPER_BODY: KeypointGroup(subparts=(BodyPart.HEAD, BodyPart.ARMS)),
        BodyPart.LOWER_BODY: KeypointGroup(subparts=(BodyPart.LEGS,)),
        BodyPart.HEAD: KeypointGroup(
            keypoints=(
                CocoKeypoint.NOSE,
                CocoKeypoint.LEFT_EYE,
                CocoKeypoint.RIGHT_EYE,
                CocoKeypoint.LEFT_EAR,
                CocoKeypoint.RIGHT_EAR,
            )
        ),
        BodyPart.TORSO: KeypointGroup(
            keypoints=(
                CocoKeypoint.LEFT_SHOULDER,
                CocoKeypoint.RIGHT_SHOULDER,
                CocoKeypoint.LEFT_HIP,
                CocoKeypoint.RIGHT_HIP,
            )
        ),
        BodyPart.ARMS: KeypointGroup(subparts=(BodyPart.LEFT_ARM, BodyPart.RIGHT_ARM)),
        BodyPart.LEFT_ARM: KeypointGroup(
            keypoints=(CocoKeypoint.LEFT_SHOULDER, CocoKeypoint.LEFT_ELBOW, CocoKeypoint.LEFT_WRIST)
        ),
        BodyPart.RIGHT_ARM: KeypointGroup(
            keypoints=(CocoKeypoint.RIGHT_SHOULDER, CocoKeypoint.RIGHT_ELBOW, CocoKeypoint.RIGHT_WRIST)
        ),
        BodyPart.LEGS: KeypointGroup(subparts=(BodyPart.LEFT_LEG, BodyPart.RIGHT_LEG)),
        BodyPart.LEFT_LEG: KeypointGroup(
            keypoints=(CocoKeypoint.LEFT_HIP, CocoKeypoint.LEFT_KNEE, CocoKeypoint.LEFT_ANKLE)
        ),
        BodyPart.RIGHT_LEG: KeypointGroup(
            keypoints=(CocoKeypoint.RIGHT_HIP, CocoKeypoint.RIGHT_KNEE, CocoKeypoint.RIGHT_ANKLE)
        ),
    },
    oks_sigmas=_OKS_SIGMAS,
    reference="mmpose configs/_base_/datasets/coco.py (keypoint order, skeleton_info, sigmas)",
)
