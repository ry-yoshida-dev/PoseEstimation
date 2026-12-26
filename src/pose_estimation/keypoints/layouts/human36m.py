from __future__ import annotations

from enum import IntEnum

from ..body_part import BodyPart
from ..edge import Edge
from ..group import KeypointGroup
from ..layout import KeypointLayout


class Human36mKeypoint(IntEnum):
    """
    The 17 Human3.6M joints used by 3D pose lifters such as VideoPose3D and MotionBERT.

    Names follow mmpose. ``ROOT`` is the pelvis, ``RIGHT_FOOT`` and ``LEFT_FOOT`` are the ankle joints, and
    ``HEAD`` is the top of the head.
    """

    ROOT = 0
    RIGHT_HIP = 1
    RIGHT_KNEE = 2
    RIGHT_FOOT = 3
    LEFT_HIP = 4
    LEFT_KNEE = 5
    LEFT_FOOT = 6
    SPINE = 7
    THORAX = 8
    NECK_BASE = 9
    HEAD = 10
    LEFT_SHOULDER = 11
    LEFT_ELBOW = 12
    LEFT_WRIST = 13
    RIGHT_SHOULDER = 14
    RIGHT_ELBOW = 15
    RIGHT_WRIST = 16


HUMAN36M_17: KeypointLayout = KeypointLayout(
    name="human36m_17",
    keypoint_type=Human36mKeypoint,
    edges=(
        Edge(Human36mKeypoint.ROOT, Human36mKeypoint.LEFT_HIP),
        Edge(Human36mKeypoint.LEFT_HIP, Human36mKeypoint.LEFT_KNEE),
        Edge(Human36mKeypoint.LEFT_KNEE, Human36mKeypoint.LEFT_FOOT),
        Edge(Human36mKeypoint.ROOT, Human36mKeypoint.RIGHT_HIP),
        Edge(Human36mKeypoint.RIGHT_HIP, Human36mKeypoint.RIGHT_KNEE),
        Edge(Human36mKeypoint.RIGHT_KNEE, Human36mKeypoint.RIGHT_FOOT),
        Edge(Human36mKeypoint.ROOT, Human36mKeypoint.SPINE),
        Edge(Human36mKeypoint.SPINE, Human36mKeypoint.THORAX),
        Edge(Human36mKeypoint.THORAX, Human36mKeypoint.NECK_BASE),
        Edge(Human36mKeypoint.NECK_BASE, Human36mKeypoint.HEAD),
        Edge(Human36mKeypoint.THORAX, Human36mKeypoint.LEFT_SHOULDER),
        Edge(Human36mKeypoint.LEFT_SHOULDER, Human36mKeypoint.LEFT_ELBOW),
        Edge(Human36mKeypoint.LEFT_ELBOW, Human36mKeypoint.LEFT_WRIST),
        Edge(Human36mKeypoint.THORAX, Human36mKeypoint.RIGHT_SHOULDER),
        Edge(Human36mKeypoint.RIGHT_SHOULDER, Human36mKeypoint.RIGHT_ELBOW),
        Edge(Human36mKeypoint.RIGHT_ELBOW, Human36mKeypoint.RIGHT_WRIST),
    ),
    groups={
        BodyPart.BODY: KeypointGroup(subparts=(BodyPart.UPPER_BODY, BodyPart.LOWER_BODY, BodyPart.TORSO)),
        BodyPart.UPPER_BODY: KeypointGroup(
            keypoints=(Human36mKeypoint.THORAX,), subparts=(BodyPart.HEAD, BodyPart.ARMS)
        ),
        BodyPart.LOWER_BODY: KeypointGroup(keypoints=(Human36mKeypoint.ROOT,), subparts=(BodyPart.LEGS,)),
        BodyPart.HEAD: KeypointGroup(keypoints=(Human36mKeypoint.NECK_BASE, Human36mKeypoint.HEAD)),
        BodyPart.TORSO: KeypointGroup(
            keypoints=(
                Human36mKeypoint.THORAX,
                Human36mKeypoint.SPINE,
                Human36mKeypoint.LEFT_SHOULDER,
                Human36mKeypoint.RIGHT_SHOULDER,
                Human36mKeypoint.ROOT,
                Human36mKeypoint.LEFT_HIP,
                Human36mKeypoint.RIGHT_HIP,
            )
        ),
        BodyPart.ARMS: KeypointGroup(subparts=(BodyPart.LEFT_ARM, BodyPart.RIGHT_ARM)),
        BodyPart.LEFT_ARM: KeypointGroup(
            keypoints=(Human36mKeypoint.LEFT_SHOULDER, Human36mKeypoint.LEFT_ELBOW, Human36mKeypoint.LEFT_WRIST)
        ),
        BodyPart.RIGHT_ARM: KeypointGroup(
            keypoints=(Human36mKeypoint.RIGHT_SHOULDER, Human36mKeypoint.RIGHT_ELBOW, Human36mKeypoint.RIGHT_WRIST)
        ),
        BodyPart.LEGS: KeypointGroup(subparts=(BodyPart.LEFT_LEG, BodyPart.RIGHT_LEG)),
        BodyPart.LEFT_LEG: KeypointGroup(
            keypoints=(Human36mKeypoint.LEFT_HIP, Human36mKeypoint.LEFT_KNEE, Human36mKeypoint.LEFT_FOOT)
        ),
        BodyPart.RIGHT_LEG: KeypointGroup(
            keypoints=(Human36mKeypoint.RIGHT_HIP, Human36mKeypoint.RIGHT_KNEE, Human36mKeypoint.RIGHT_FOOT)
        ),
    },
    reference="mmpose configs/_base_/datasets/h36m.py (keypoint order, skeleton_info; no sigmas)",
)
