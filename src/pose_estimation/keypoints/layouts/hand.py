from __future__ import annotations

from enum import IntEnum

from ..body_part import BodyPart
from ..edge import Edge
from ..group import KeypointGroup
from ..layout import KeypointLayout


class HandKeypoint(IntEnum):
    """
    The 21 landmarks of one hand: the wrist, then four points per finger from the base to the tip.

    The order matches mmpose's hand datasets (``wrist``, ``thumb1..4``, ``forefinger1..4``, ...), OpenPose's hand
    output and MediaPipe Hands; joint names are anatomical (CMC, MCP, IP/PIP, DIP, tip). A standalone hand does not
    know which hand it is, so every landmark is on the midline (``Side.CENTER``); whole-body layouts prefix the
    names with ``left_hand_`` and ``right_hand_`` instead.
    """

    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_FINGER_MCP = 5
    INDEX_FINGER_PIP = 6
    INDEX_FINGER_DIP = 7
    INDEX_FINGER_TIP = 8
    MIDDLE_FINGER_MCP = 9
    MIDDLE_FINGER_PIP = 10
    MIDDLE_FINGER_DIP = 11
    MIDDLE_FINGER_TIP = 12
    RING_FINGER_MCP = 13
    RING_FINGER_PIP = 14
    RING_FINGER_DIP = 15
    RING_FINGER_TIP = 16
    LITTLE_FINGER_MCP = 17
    LITTLE_FINGER_PIP = 18
    LITTLE_FINGER_DIP = 19
    LITTLE_FINGER_TIP = 20


# fmt: off
_OKS_SIGMAS: tuple[float, ...] = (
    0.029, 0.022, 0.035, 0.037, 0.047, 0.026, 0.025, 0.024, 0.035, 0.018,
    0.024, 0.022, 0.026, 0.017, 0.021, 0.021, 0.032, 0.02, 0.019, 0.022,
    0.031,
)
# fmt: on

HAND_21: KeypointLayout = KeypointLayout(
    name="hand_21",
    keypoint_type=HandKeypoint,
    edges=(
        Edge(HandKeypoint.WRIST, HandKeypoint.THUMB_CMC),
        Edge(HandKeypoint.THUMB_CMC, HandKeypoint.THUMB_MCP),
        Edge(HandKeypoint.THUMB_MCP, HandKeypoint.THUMB_IP),
        Edge(HandKeypoint.THUMB_IP, HandKeypoint.THUMB_TIP),
        Edge(HandKeypoint.WRIST, HandKeypoint.INDEX_FINGER_MCP),
        Edge(HandKeypoint.INDEX_FINGER_MCP, HandKeypoint.INDEX_FINGER_PIP),
        Edge(HandKeypoint.INDEX_FINGER_PIP, HandKeypoint.INDEX_FINGER_DIP),
        Edge(HandKeypoint.INDEX_FINGER_DIP, HandKeypoint.INDEX_FINGER_TIP),
        Edge(HandKeypoint.WRIST, HandKeypoint.MIDDLE_FINGER_MCP),
        Edge(HandKeypoint.MIDDLE_FINGER_MCP, HandKeypoint.MIDDLE_FINGER_PIP),
        Edge(HandKeypoint.MIDDLE_FINGER_PIP, HandKeypoint.MIDDLE_FINGER_DIP),
        Edge(HandKeypoint.MIDDLE_FINGER_DIP, HandKeypoint.MIDDLE_FINGER_TIP),
        Edge(HandKeypoint.WRIST, HandKeypoint.RING_FINGER_MCP),
        Edge(HandKeypoint.RING_FINGER_MCP, HandKeypoint.RING_FINGER_PIP),
        Edge(HandKeypoint.RING_FINGER_PIP, HandKeypoint.RING_FINGER_DIP),
        Edge(HandKeypoint.RING_FINGER_DIP, HandKeypoint.RING_FINGER_TIP),
        Edge(HandKeypoint.WRIST, HandKeypoint.LITTLE_FINGER_MCP),
        Edge(HandKeypoint.LITTLE_FINGER_MCP, HandKeypoint.LITTLE_FINGER_PIP),
        Edge(HandKeypoint.LITTLE_FINGER_PIP, HandKeypoint.LITTLE_FINGER_DIP),
        Edge(HandKeypoint.LITTLE_FINGER_DIP, HandKeypoint.LITTLE_FINGER_TIP),
    ),
    groups={
        BodyPart.HAND: KeypointGroup(
            keypoints=(HandKeypoint.WRIST,),
            subparts=(
                BodyPart.THUMB,
                BodyPart.INDEX_FINGER,
                BodyPart.MIDDLE_FINGER,
                BodyPart.RING_FINGER,
                BodyPart.LITTLE_FINGER,
            ),
        ),
        BodyPart.THUMB: KeypointGroup(
            keypoints=(HandKeypoint.THUMB_CMC, HandKeypoint.THUMB_MCP, HandKeypoint.THUMB_IP, HandKeypoint.THUMB_TIP)
        ),
        BodyPart.INDEX_FINGER: KeypointGroup(
            keypoints=(
                HandKeypoint.INDEX_FINGER_MCP,
                HandKeypoint.INDEX_FINGER_PIP,
                HandKeypoint.INDEX_FINGER_DIP,
                HandKeypoint.INDEX_FINGER_TIP,
            )
        ),
        BodyPart.MIDDLE_FINGER: KeypointGroup(
            keypoints=(
                HandKeypoint.MIDDLE_FINGER_MCP,
                HandKeypoint.MIDDLE_FINGER_PIP,
                HandKeypoint.MIDDLE_FINGER_DIP,
                HandKeypoint.MIDDLE_FINGER_TIP,
            )
        ),
        BodyPart.RING_FINGER: KeypointGroup(
            keypoints=(
                HandKeypoint.RING_FINGER_MCP,
                HandKeypoint.RING_FINGER_PIP,
                HandKeypoint.RING_FINGER_DIP,
                HandKeypoint.RING_FINGER_TIP,
            )
        ),
        BodyPart.LITTLE_FINGER: KeypointGroup(
            keypoints=(
                HandKeypoint.LITTLE_FINGER_MCP,
                HandKeypoint.LITTLE_FINGER_PIP,
                HandKeypoint.LITTLE_FINGER_DIP,
                HandKeypoint.LITTLE_FINGER_TIP,
            )
        ),
    },
    oks_sigmas=_OKS_SIGMAS,
    reference="mmpose configs/_base_/datasets/coco_wholebody_hand.py (keypoint order, skeleton_info, sigmas)",
)
