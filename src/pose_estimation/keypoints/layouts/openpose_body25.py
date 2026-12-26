from __future__ import annotations

from enum import IntEnum

from ..body_part import BodyPart
from ..edge import Edge
from ..group import KeypointGroup
from ..layout import KeypointLayout


class Body25Keypoint(IntEnum):
    """
    The 25 keypoints of OpenPose, for exchanging poses with tools that expect them.

    A COCO-style body with neck and mid-hip, then the feet.

    OpenPose's names are converted to snake_case (``RShoulder`` becomes ``RIGHT_SHOULDER``, ``MidHip`` becomes
    ``MID_HIP``); its trailing ``Background`` channel is not a keypoint and is left out.
    """

    NOSE = 0
    NECK = 1
    RIGHT_SHOULDER = 2
    RIGHT_ELBOW = 3
    RIGHT_WRIST = 4
    LEFT_SHOULDER = 5
    LEFT_ELBOW = 6
    LEFT_WRIST = 7
    MID_HIP = 8
    RIGHT_HIP = 9
    RIGHT_KNEE = 10
    RIGHT_ANKLE = 11
    LEFT_HIP = 12
    LEFT_KNEE = 13
    LEFT_ANKLE = 14
    RIGHT_EYE = 15
    LEFT_EYE = 16
    RIGHT_EAR = 17
    LEFT_EAR = 18
    LEFT_BIG_TOE = 19
    LEFT_SMALL_TOE = 20
    LEFT_HEEL = 21
    RIGHT_BIG_TOE = 22
    RIGHT_SMALL_TOE = 23
    RIGHT_HEEL = 24


OPENPOSE_BODY_25: KeypointLayout = KeypointLayout(
    name="openpose_body_25",
    keypoint_type=Body25Keypoint,
    edges=(
        Edge(Body25Keypoint.NECK, Body25Keypoint.MID_HIP),
        Edge(Body25Keypoint.NECK, Body25Keypoint.RIGHT_SHOULDER),
        Edge(Body25Keypoint.NECK, Body25Keypoint.LEFT_SHOULDER),
        Edge(Body25Keypoint.RIGHT_SHOULDER, Body25Keypoint.RIGHT_ELBOW),
        Edge(Body25Keypoint.RIGHT_ELBOW, Body25Keypoint.RIGHT_WRIST),
        Edge(Body25Keypoint.LEFT_SHOULDER, Body25Keypoint.LEFT_ELBOW),
        Edge(Body25Keypoint.LEFT_ELBOW, Body25Keypoint.LEFT_WRIST),
        Edge(Body25Keypoint.MID_HIP, Body25Keypoint.RIGHT_HIP),
        Edge(Body25Keypoint.RIGHT_HIP, Body25Keypoint.RIGHT_KNEE),
        Edge(Body25Keypoint.RIGHT_KNEE, Body25Keypoint.RIGHT_ANKLE),
        Edge(Body25Keypoint.MID_HIP, Body25Keypoint.LEFT_HIP),
        Edge(Body25Keypoint.LEFT_HIP, Body25Keypoint.LEFT_KNEE),
        Edge(Body25Keypoint.LEFT_KNEE, Body25Keypoint.LEFT_ANKLE),
        Edge(Body25Keypoint.NECK, Body25Keypoint.NOSE),
        Edge(Body25Keypoint.NOSE, Body25Keypoint.RIGHT_EYE),
        Edge(Body25Keypoint.RIGHT_EYE, Body25Keypoint.RIGHT_EAR),
        Edge(Body25Keypoint.NOSE, Body25Keypoint.LEFT_EYE),
        Edge(Body25Keypoint.LEFT_EYE, Body25Keypoint.LEFT_EAR),
        Edge(Body25Keypoint.LEFT_ANKLE, Body25Keypoint.LEFT_BIG_TOE),
        Edge(Body25Keypoint.LEFT_BIG_TOE, Body25Keypoint.LEFT_SMALL_TOE),
        Edge(Body25Keypoint.LEFT_ANKLE, Body25Keypoint.LEFT_HEEL),
        Edge(Body25Keypoint.RIGHT_ANKLE, Body25Keypoint.RIGHT_BIG_TOE),
        Edge(Body25Keypoint.RIGHT_BIG_TOE, Body25Keypoint.RIGHT_SMALL_TOE),
        Edge(Body25Keypoint.RIGHT_ANKLE, Body25Keypoint.RIGHT_HEEL),
    ),
    groups={
        BodyPart.BODY: KeypointGroup(subparts=(BodyPart.UPPER_BODY, BodyPart.LOWER_BODY, BodyPart.TORSO)),
        BodyPart.UPPER_BODY: KeypointGroup(keypoints=(Body25Keypoint.NECK,), subparts=(BodyPart.HEAD, BodyPart.ARMS)),
        BodyPart.LOWER_BODY: KeypointGroup(
            keypoints=(Body25Keypoint.MID_HIP,), subparts=(BodyPart.LEGS, BodyPart.FEET)
        ),
        BodyPart.HEAD: KeypointGroup(
            keypoints=(
                Body25Keypoint.NOSE,
                Body25Keypoint.RIGHT_EYE,
                Body25Keypoint.LEFT_EYE,
                Body25Keypoint.RIGHT_EAR,
                Body25Keypoint.LEFT_EAR,
            )
        ),
        BodyPart.TORSO: KeypointGroup(
            keypoints=(
                Body25Keypoint.NECK,
                Body25Keypoint.RIGHT_SHOULDER,
                Body25Keypoint.LEFT_SHOULDER,
                Body25Keypoint.MID_HIP,
                Body25Keypoint.RIGHT_HIP,
                Body25Keypoint.LEFT_HIP,
            )
        ),
        BodyPart.ARMS: KeypointGroup(subparts=(BodyPart.LEFT_ARM, BodyPart.RIGHT_ARM)),
        BodyPart.LEFT_ARM: KeypointGroup(
            keypoints=(Body25Keypoint.LEFT_SHOULDER, Body25Keypoint.LEFT_ELBOW, Body25Keypoint.LEFT_WRIST)
        ),
        BodyPart.RIGHT_ARM: KeypointGroup(
            keypoints=(Body25Keypoint.RIGHT_SHOULDER, Body25Keypoint.RIGHT_ELBOW, Body25Keypoint.RIGHT_WRIST)
        ),
        BodyPart.LEGS: KeypointGroup(subparts=(BodyPart.LEFT_LEG, BodyPart.RIGHT_LEG)),
        BodyPart.LEFT_LEG: KeypointGroup(
            keypoints=(Body25Keypoint.LEFT_HIP, Body25Keypoint.LEFT_KNEE, Body25Keypoint.LEFT_ANKLE)
        ),
        BodyPart.RIGHT_LEG: KeypointGroup(
            keypoints=(Body25Keypoint.RIGHT_HIP, Body25Keypoint.RIGHT_KNEE, Body25Keypoint.RIGHT_ANKLE)
        ),
        BodyPart.FEET: KeypointGroup(subparts=(BodyPart.LEFT_FOOT, BodyPart.RIGHT_FOOT)),
        BodyPart.LEFT_FOOT: KeypointGroup(
            keypoints=(Body25Keypoint.LEFT_BIG_TOE, Body25Keypoint.LEFT_SMALL_TOE, Body25Keypoint.LEFT_HEEL)
        ),
        BodyPart.RIGHT_FOOT: KeypointGroup(
            keypoints=(Body25Keypoint.RIGHT_BIG_TOE, Body25Keypoint.RIGHT_SMALL_TOE, Body25Keypoint.RIGHT_HEEL)
        ),
    },
    reference=(
        "OpenPose doc/02_output.md (POSE_BODY_25_BODY_PARTS order) and "
        + "include/openpose/pose/poseParametersRender.hpp (POSE_BODY_25_PAIRS_RENDER_GPU)"
    ),
)
