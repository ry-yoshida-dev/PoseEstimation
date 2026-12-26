from __future__ import annotations

from enum import IntEnum

from ..body_part import BodyPart
from ..edge import Edge
from ..group import KeypointGroup
from ..layout import KeypointLayout
from .face import FACE_68, FaceKeypoint
from .hand import HAND_21, HandKeypoint


class WholeBodyKeypoint(IntEnum):
    """
    COCO-WholeBody keypoints: COCO body (0-16), feet (17-22), face (23-90), left hand (91-111), right hand (112-132).

    The feet list the left foot before the right (big toe, small toe, heel), unlike Halpe. The face block repeats
    :class:`FaceKeypoint` and the hand blocks repeat :class:`HandKeypoint` with a ``LEFT_HAND_`` or ``RIGHT_HAND_``
    prefix; sides are the subject's own throughout, so the left hand block is the person's left hand.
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
    LEFT_BIG_TOE = 17
    LEFT_SMALL_TOE = 18
    LEFT_HEEL = 19
    RIGHT_BIG_TOE = 20
    RIGHT_SMALL_TOE = 21
    RIGHT_HEEL = 22
    RIGHT_JAW_0 = 23
    RIGHT_JAW_1 = 24
    RIGHT_JAW_2 = 25
    RIGHT_JAW_3 = 26
    RIGHT_JAW_4 = 27
    RIGHT_JAW_5 = 28
    RIGHT_JAW_6 = 29
    RIGHT_JAW_7 = 30
    CHIN = 31
    LEFT_JAW_7 = 32
    LEFT_JAW_6 = 33
    LEFT_JAW_5 = 34
    LEFT_JAW_4 = 35
    LEFT_JAW_3 = 36
    LEFT_JAW_2 = 37
    LEFT_JAW_1 = 38
    LEFT_JAW_0 = 39
    RIGHT_EYEBROW_0 = 40
    RIGHT_EYEBROW_1 = 41
    RIGHT_EYEBROW_2 = 42
    RIGHT_EYEBROW_3 = 43
    RIGHT_EYEBROW_4 = 44
    LEFT_EYEBROW_4 = 45
    LEFT_EYEBROW_3 = 46
    LEFT_EYEBROW_2 = 47
    LEFT_EYEBROW_1 = 48
    LEFT_EYEBROW_0 = 49
    NOSE_BRIDGE_0 = 50
    NOSE_BRIDGE_1 = 51
    NOSE_BRIDGE_2 = 52
    NOSE_BRIDGE_3 = 53
    RIGHT_NOSE_BASE_1 = 54
    RIGHT_NOSE_BASE_0 = 55
    NOSE_BASE_CENTER = 56
    LEFT_NOSE_BASE_0 = 57
    LEFT_NOSE_BASE_1 = 58
    RIGHT_EYE_OUTER_CORNER = 59
    RIGHT_EYE_UPPER_OUTER = 60
    RIGHT_EYE_UPPER_INNER = 61
    RIGHT_EYE_INNER_CORNER = 62
    RIGHT_EYE_LOWER_INNER = 63
    RIGHT_EYE_LOWER_OUTER = 64
    LEFT_EYE_INNER_CORNER = 65
    LEFT_EYE_UPPER_INNER = 66
    LEFT_EYE_UPPER_OUTER = 67
    LEFT_EYE_OUTER_CORNER = 68
    LEFT_EYE_LOWER_OUTER = 69
    LEFT_EYE_LOWER_INNER = 70
    RIGHT_OUTER_LIP_CORNER = 71
    RIGHT_OUTER_UPPER_LIP_1 = 72
    RIGHT_OUTER_UPPER_LIP_0 = 73
    OUTER_UPPER_LIP_CENTER = 74
    LEFT_OUTER_UPPER_LIP_0 = 75
    LEFT_OUTER_UPPER_LIP_1 = 76
    LEFT_OUTER_LIP_CORNER = 77
    LEFT_OUTER_LOWER_LIP_1 = 78
    LEFT_OUTER_LOWER_LIP_0 = 79
    OUTER_LOWER_LIP_CENTER = 80
    RIGHT_OUTER_LOWER_LIP_0 = 81
    RIGHT_OUTER_LOWER_LIP_1 = 82
    RIGHT_INNER_LIP_CORNER = 83
    RIGHT_INNER_UPPER_LIP = 84
    INNER_UPPER_LIP_CENTER = 85
    LEFT_INNER_UPPER_LIP = 86
    LEFT_INNER_LIP_CORNER = 87
    LEFT_INNER_LOWER_LIP = 88
    INNER_LOWER_LIP_CENTER = 89
    RIGHT_INNER_LOWER_LIP = 90
    LEFT_HAND_WRIST = 91
    LEFT_HAND_THUMB_CMC = 92
    LEFT_HAND_THUMB_MCP = 93
    LEFT_HAND_THUMB_IP = 94
    LEFT_HAND_THUMB_TIP = 95
    LEFT_HAND_INDEX_FINGER_MCP = 96
    LEFT_HAND_INDEX_FINGER_PIP = 97
    LEFT_HAND_INDEX_FINGER_DIP = 98
    LEFT_HAND_INDEX_FINGER_TIP = 99
    LEFT_HAND_MIDDLE_FINGER_MCP = 100
    LEFT_HAND_MIDDLE_FINGER_PIP = 101
    LEFT_HAND_MIDDLE_FINGER_DIP = 102
    LEFT_HAND_MIDDLE_FINGER_TIP = 103
    LEFT_HAND_RING_FINGER_MCP = 104
    LEFT_HAND_RING_FINGER_PIP = 105
    LEFT_HAND_RING_FINGER_DIP = 106
    LEFT_HAND_RING_FINGER_TIP = 107
    LEFT_HAND_LITTLE_FINGER_MCP = 108
    LEFT_HAND_LITTLE_FINGER_PIP = 109
    LEFT_HAND_LITTLE_FINGER_DIP = 110
    LEFT_HAND_LITTLE_FINGER_TIP = 111
    RIGHT_HAND_WRIST = 112
    RIGHT_HAND_THUMB_CMC = 113
    RIGHT_HAND_THUMB_MCP = 114
    RIGHT_HAND_THUMB_IP = 115
    RIGHT_HAND_THUMB_TIP = 116
    RIGHT_HAND_INDEX_FINGER_MCP = 117
    RIGHT_HAND_INDEX_FINGER_PIP = 118
    RIGHT_HAND_INDEX_FINGER_DIP = 119
    RIGHT_HAND_INDEX_FINGER_TIP = 120
    RIGHT_HAND_MIDDLE_FINGER_MCP = 121
    RIGHT_HAND_MIDDLE_FINGER_PIP = 122
    RIGHT_HAND_MIDDLE_FINGER_DIP = 123
    RIGHT_HAND_MIDDLE_FINGER_TIP = 124
    RIGHT_HAND_RING_FINGER_MCP = 125
    RIGHT_HAND_RING_FINGER_PIP = 126
    RIGHT_HAND_RING_FINGER_DIP = 127
    RIGHT_HAND_RING_FINGER_TIP = 128
    RIGHT_HAND_LITTLE_FINGER_MCP = 129
    RIGHT_HAND_LITTLE_FINGER_PIP = 130
    RIGHT_HAND_LITTLE_FINGER_DIP = 131
    RIGHT_HAND_LITTLE_FINGER_TIP = 132


def _from_face(keypoint: FaceKeypoint) -> WholeBodyKeypoint:
    return WholeBodyKeypoint[keypoint.name]


def _from_hand(prefix: str, keypoint: HandKeypoint) -> WholeBodyKeypoint:
    return WholeBodyKeypoint[prefix + keypoint.name]


_BODY_EDGES: tuple[Edge, ...] = (
    Edge(WholeBodyKeypoint.LEFT_ANKLE, WholeBodyKeypoint.LEFT_KNEE),
    Edge(WholeBodyKeypoint.LEFT_KNEE, WholeBodyKeypoint.LEFT_HIP),
    Edge(WholeBodyKeypoint.RIGHT_ANKLE, WholeBodyKeypoint.RIGHT_KNEE),
    Edge(WholeBodyKeypoint.RIGHT_KNEE, WholeBodyKeypoint.RIGHT_HIP),
    Edge(WholeBodyKeypoint.LEFT_HIP, WholeBodyKeypoint.RIGHT_HIP),
    Edge(WholeBodyKeypoint.LEFT_SHOULDER, WholeBodyKeypoint.LEFT_HIP),
    Edge(WholeBodyKeypoint.RIGHT_SHOULDER, WholeBodyKeypoint.RIGHT_HIP),
    Edge(WholeBodyKeypoint.LEFT_SHOULDER, WholeBodyKeypoint.RIGHT_SHOULDER),
    Edge(WholeBodyKeypoint.LEFT_SHOULDER, WholeBodyKeypoint.LEFT_ELBOW),
    Edge(WholeBodyKeypoint.RIGHT_SHOULDER, WholeBodyKeypoint.RIGHT_ELBOW),
    Edge(WholeBodyKeypoint.LEFT_ELBOW, WholeBodyKeypoint.LEFT_WRIST),
    Edge(WholeBodyKeypoint.RIGHT_ELBOW, WholeBodyKeypoint.RIGHT_WRIST),
    Edge(WholeBodyKeypoint.LEFT_EYE, WholeBodyKeypoint.RIGHT_EYE),
    Edge(WholeBodyKeypoint.NOSE, WholeBodyKeypoint.LEFT_EYE),
    Edge(WholeBodyKeypoint.NOSE, WholeBodyKeypoint.RIGHT_EYE),
    Edge(WholeBodyKeypoint.LEFT_EYE, WholeBodyKeypoint.LEFT_EAR),
    Edge(WholeBodyKeypoint.RIGHT_EYE, WholeBodyKeypoint.RIGHT_EAR),
    Edge(WholeBodyKeypoint.LEFT_EAR, WholeBodyKeypoint.LEFT_SHOULDER),
    Edge(WholeBodyKeypoint.RIGHT_EAR, WholeBodyKeypoint.RIGHT_SHOULDER),
    Edge(WholeBodyKeypoint.LEFT_ANKLE, WholeBodyKeypoint.LEFT_BIG_TOE),
    Edge(WholeBodyKeypoint.LEFT_ANKLE, WholeBodyKeypoint.LEFT_SMALL_TOE),
    Edge(WholeBodyKeypoint.LEFT_ANKLE, WholeBodyKeypoint.LEFT_HEEL),
    Edge(WholeBodyKeypoint.RIGHT_ANKLE, WholeBodyKeypoint.RIGHT_BIG_TOE),
    Edge(WholeBodyKeypoint.RIGHT_ANKLE, WholeBodyKeypoint.RIGHT_SMALL_TOE),
    Edge(WholeBodyKeypoint.RIGHT_ANKLE, WholeBodyKeypoint.RIGHT_HEEL),
)
_FACE_EDGES: tuple[Edge, ...] = tuple(
    Edge(_from_face(FaceKeypoint(edge.start)), _from_face(FaceKeypoint(edge.end))) for edge in FACE_68.edges
)
_HAND_EDGES: tuple[Edge, ...] = tuple(
    Edge(_from_hand(prefix, HandKeypoint(edge.start)), _from_hand(prefix, HandKeypoint(edge.end)))
    for prefix in ("LEFT_HAND_", "RIGHT_HAND_")
    for edge in HAND_21.edges
)
_FACE_GROUPS: dict[BodyPart, KeypointGroup] = {
    part: KeypointGroup(
        keypoints=tuple(_from_face(FaceKeypoint(keypoint)) for keypoint in group.keypoints),
        subparts=group.subparts,
    )
    for part, group in FACE_68.groups.items()
}

# fmt: off
_OKS_SIGMAS: tuple[float, ...] = (
    0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062,
    0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089, 0.068, 0.066, 0.066,
    0.092, 0.094, 0.094, 0.042, 0.043, 0.044, 0.043, 0.04, 0.035, 0.031,
    0.025, 0.02, 0.023, 0.029, 0.032, 0.037, 0.038, 0.043, 0.041, 0.045,
    0.013, 0.012, 0.011, 0.011, 0.012, 0.012, 0.011, 0.011, 0.013, 0.015,
    0.009, 0.007, 0.007, 0.007, 0.012, 0.009, 0.008, 0.016, 0.01, 0.017,
    0.011, 0.009, 0.011, 0.009, 0.007, 0.013, 0.008, 0.011, 0.012, 0.01,
    0.034, 0.008, 0.008, 0.009, 0.008, 0.008, 0.007, 0.01, 0.008, 0.009,
    0.009, 0.009, 0.007, 0.007, 0.008, 0.011, 0.008, 0.008, 0.008, 0.01,
    0.008, 0.029, 0.022, 0.035, 0.037, 0.047, 0.026, 0.025, 0.024, 0.035,
    0.018, 0.024, 0.022, 0.026, 0.017, 0.021, 0.021, 0.032, 0.02, 0.019,
    0.022, 0.031, 0.029, 0.022, 0.035, 0.037, 0.047, 0.026, 0.025, 0.024,
    0.035, 0.018, 0.024, 0.022, 0.026, 0.017, 0.021, 0.021, 0.032, 0.02,
    0.019, 0.022, 0.031,
)
# fmt: on

COCO_WHOLEBODY_133: KeypointLayout = KeypointLayout(
    name="coco_wholebody_133",
    keypoint_type=WholeBodyKeypoint,
    # Body, feet and hand edges follow mmpose; the face edges are FACE_68's, as mmpose defines none for the face.
    edges=_BODY_EDGES + _FACE_EDGES + _HAND_EDGES,
    groups={
        BodyPart.BODY: KeypointGroup(subparts=(BodyPart.UPPER_BODY, BodyPart.LOWER_BODY, BodyPart.TORSO)),
        BodyPart.UPPER_BODY: KeypointGroup(subparts=(BodyPart.HEAD, BodyPart.ARMS, BodyPart.HANDS)),
        BodyPart.LOWER_BODY: KeypointGroup(subparts=(BodyPart.LEGS, BodyPart.FEET)),
        BodyPart.HEAD: KeypointGroup(
            keypoints=(
                WholeBodyKeypoint.NOSE,
                WholeBodyKeypoint.LEFT_EYE,
                WholeBodyKeypoint.RIGHT_EYE,
                WholeBodyKeypoint.LEFT_EAR,
                WholeBodyKeypoint.RIGHT_EAR,
            ),
            subparts=(BodyPart.FACE,),
        ),
        BodyPart.TORSO: KeypointGroup(
            keypoints=(
                WholeBodyKeypoint.LEFT_SHOULDER,
                WholeBodyKeypoint.RIGHT_SHOULDER,
                WholeBodyKeypoint.LEFT_HIP,
                WholeBodyKeypoint.RIGHT_HIP,
            )
        ),
        BodyPart.ARMS: KeypointGroup(subparts=(BodyPart.LEFT_ARM, BodyPart.RIGHT_ARM)),
        BodyPart.LEFT_ARM: KeypointGroup(
            keypoints=(WholeBodyKeypoint.LEFT_SHOULDER, WholeBodyKeypoint.LEFT_ELBOW, WholeBodyKeypoint.LEFT_WRIST)
        ),
        BodyPart.RIGHT_ARM: KeypointGroup(
            keypoints=(WholeBodyKeypoint.RIGHT_SHOULDER, WholeBodyKeypoint.RIGHT_ELBOW, WholeBodyKeypoint.RIGHT_WRIST)
        ),
        BodyPart.HANDS: KeypointGroup(subparts=(BodyPart.LEFT_HAND, BodyPart.RIGHT_HAND)),
        BodyPart.LEFT_HAND: KeypointGroup(
            keypoints=tuple(_from_hand("LEFT_HAND_", HandKeypoint(keypoint)) for keypoint in HAND_21.keypoints)
        ),
        BodyPart.RIGHT_HAND: KeypointGroup(
            keypoints=tuple(_from_hand("RIGHT_HAND_", HandKeypoint(keypoint)) for keypoint in HAND_21.keypoints)
        ),
        BodyPart.LEGS: KeypointGroup(subparts=(BodyPart.LEFT_LEG, BodyPart.RIGHT_LEG)),
        BodyPart.LEFT_LEG: KeypointGroup(
            keypoints=(WholeBodyKeypoint.LEFT_HIP, WholeBodyKeypoint.LEFT_KNEE, WholeBodyKeypoint.LEFT_ANKLE)
        ),
        BodyPart.RIGHT_LEG: KeypointGroup(
            keypoints=(WholeBodyKeypoint.RIGHT_HIP, WholeBodyKeypoint.RIGHT_KNEE, WholeBodyKeypoint.RIGHT_ANKLE)
        ),
        BodyPart.FEET: KeypointGroup(subparts=(BodyPart.LEFT_FOOT, BodyPart.RIGHT_FOOT)),
        BodyPart.LEFT_FOOT: KeypointGroup(
            keypoints=(WholeBodyKeypoint.LEFT_BIG_TOE, WholeBodyKeypoint.LEFT_SMALL_TOE, WholeBodyKeypoint.LEFT_HEEL)
        ),
        BodyPart.RIGHT_FOOT: KeypointGroup(
            keypoints=(
                WholeBodyKeypoint.RIGHT_BIG_TOE,
                WholeBodyKeypoint.RIGHT_SMALL_TOE,
                WholeBodyKeypoint.RIGHT_HEEL,
            )
        ),
        **_FACE_GROUPS,
    },
    oks_sigmas=_OKS_SIGMAS,
    reference="mmpose configs/_base_/datasets/coco_wholebody.py (keypoint order, skeleton_info, swap pairs, sigmas)",
)
