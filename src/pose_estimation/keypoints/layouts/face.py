from __future__ import annotations

from enum import IntEnum

from ..body_part import BodyPart
from ..edge import Edge
from ..group import KeypointGroup
from ..layout import KeypointLayout


class FaceKeypoint(IntEnum):
    """
    The 68 facial landmarks of whole-body poses, for a face handled on its own.

    They are the iBUG 300-W markup, as COCO-WholeBody uses it (``face-0`` to ``face-67``).

    Sides are the subject's own, as everywhere in this package: the markup starts the jawline at the subject's right
    ear, which appears on the left of the image when the face looks at the camera, so ``RIGHT_JAW_0`` is index 0.
    Names describe the position within each contour, and numbered names count from the outside towards the midline
    (``RIGHT_JAW_0`` at the ear, ``RIGHT_JAW_7`` next to the chin), so that each name's left-right mirror is the same
    name with the other side; the derived flip pairs equal mmpose's ``swap`` table.
    """

    RIGHT_JAW_0 = 0
    RIGHT_JAW_1 = 1
    RIGHT_JAW_2 = 2
    RIGHT_JAW_3 = 3
    RIGHT_JAW_4 = 4
    RIGHT_JAW_5 = 5
    RIGHT_JAW_6 = 6
    RIGHT_JAW_7 = 7
    CHIN = 8
    LEFT_JAW_7 = 9
    LEFT_JAW_6 = 10
    LEFT_JAW_5 = 11
    LEFT_JAW_4 = 12
    LEFT_JAW_3 = 13
    LEFT_JAW_2 = 14
    LEFT_JAW_1 = 15
    LEFT_JAW_0 = 16
    RIGHT_EYEBROW_0 = 17
    RIGHT_EYEBROW_1 = 18
    RIGHT_EYEBROW_2 = 19
    RIGHT_EYEBROW_3 = 20
    RIGHT_EYEBROW_4 = 21
    LEFT_EYEBROW_4 = 22
    LEFT_EYEBROW_3 = 23
    LEFT_EYEBROW_2 = 24
    LEFT_EYEBROW_1 = 25
    LEFT_EYEBROW_0 = 26
    NOSE_BRIDGE_0 = 27
    NOSE_BRIDGE_1 = 28
    NOSE_BRIDGE_2 = 29
    NOSE_BRIDGE_3 = 30
    RIGHT_NOSE_BASE_1 = 31
    RIGHT_NOSE_BASE_0 = 32
    NOSE_BASE_CENTER = 33
    LEFT_NOSE_BASE_0 = 34
    LEFT_NOSE_BASE_1 = 35
    RIGHT_EYE_OUTER_CORNER = 36
    RIGHT_EYE_UPPER_OUTER = 37
    RIGHT_EYE_UPPER_INNER = 38
    RIGHT_EYE_INNER_CORNER = 39
    RIGHT_EYE_LOWER_INNER = 40
    RIGHT_EYE_LOWER_OUTER = 41
    LEFT_EYE_INNER_CORNER = 42
    LEFT_EYE_UPPER_INNER = 43
    LEFT_EYE_UPPER_OUTER = 44
    LEFT_EYE_OUTER_CORNER = 45
    LEFT_EYE_LOWER_OUTER = 46
    LEFT_EYE_LOWER_INNER = 47
    RIGHT_OUTER_LIP_CORNER = 48
    RIGHT_OUTER_UPPER_LIP_1 = 49
    RIGHT_OUTER_UPPER_LIP_0 = 50
    OUTER_UPPER_LIP_CENTER = 51
    LEFT_OUTER_UPPER_LIP_0 = 52
    LEFT_OUTER_UPPER_LIP_1 = 53
    LEFT_OUTER_LIP_CORNER = 54
    LEFT_OUTER_LOWER_LIP_1 = 55
    LEFT_OUTER_LOWER_LIP_0 = 56
    OUTER_LOWER_LIP_CENTER = 57
    RIGHT_OUTER_LOWER_LIP_0 = 58
    RIGHT_OUTER_LOWER_LIP_1 = 59
    RIGHT_INNER_LIP_CORNER = 60
    RIGHT_INNER_UPPER_LIP = 61
    INNER_UPPER_LIP_CENTER = 62
    LEFT_INNER_UPPER_LIP = 63
    LEFT_INNER_LIP_CORNER = 64
    LEFT_INNER_LOWER_LIP = 65
    INNER_LOWER_LIP_CENTER = 66
    RIGHT_INNER_LOWER_LIP = 67


FACE_68: KeypointLayout = KeypointLayout(
    name="face_68",
    keypoint_type=FaceKeypoint,
    # The source defines no skeleton; these are the usual landmark contours: open polylines for the jawline,
    # eyebrows and nose (with the tip joined to the base), closed loops for the eyes and lips.
    edges=(
        Edge(FaceKeypoint.RIGHT_JAW_0, FaceKeypoint.RIGHT_JAW_1),
        Edge(FaceKeypoint.RIGHT_JAW_1, FaceKeypoint.RIGHT_JAW_2),
        Edge(FaceKeypoint.RIGHT_JAW_2, FaceKeypoint.RIGHT_JAW_3),
        Edge(FaceKeypoint.RIGHT_JAW_3, FaceKeypoint.RIGHT_JAW_4),
        Edge(FaceKeypoint.RIGHT_JAW_4, FaceKeypoint.RIGHT_JAW_5),
        Edge(FaceKeypoint.RIGHT_JAW_5, FaceKeypoint.RIGHT_JAW_6),
        Edge(FaceKeypoint.RIGHT_JAW_6, FaceKeypoint.RIGHT_JAW_7),
        Edge(FaceKeypoint.RIGHT_JAW_7, FaceKeypoint.CHIN),
        Edge(FaceKeypoint.CHIN, FaceKeypoint.LEFT_JAW_7),
        Edge(FaceKeypoint.LEFT_JAW_7, FaceKeypoint.LEFT_JAW_6),
        Edge(FaceKeypoint.LEFT_JAW_6, FaceKeypoint.LEFT_JAW_5),
        Edge(FaceKeypoint.LEFT_JAW_5, FaceKeypoint.LEFT_JAW_4),
        Edge(FaceKeypoint.LEFT_JAW_4, FaceKeypoint.LEFT_JAW_3),
        Edge(FaceKeypoint.LEFT_JAW_3, FaceKeypoint.LEFT_JAW_2),
        Edge(FaceKeypoint.LEFT_JAW_2, FaceKeypoint.LEFT_JAW_1),
        Edge(FaceKeypoint.LEFT_JAW_1, FaceKeypoint.LEFT_JAW_0),
        Edge(FaceKeypoint.RIGHT_EYEBROW_0, FaceKeypoint.RIGHT_EYEBROW_1),
        Edge(FaceKeypoint.RIGHT_EYEBROW_1, FaceKeypoint.RIGHT_EYEBROW_2),
        Edge(FaceKeypoint.RIGHT_EYEBROW_2, FaceKeypoint.RIGHT_EYEBROW_3),
        Edge(FaceKeypoint.RIGHT_EYEBROW_3, FaceKeypoint.RIGHT_EYEBROW_4),
        Edge(FaceKeypoint.LEFT_EYEBROW_4, FaceKeypoint.LEFT_EYEBROW_3),
        Edge(FaceKeypoint.LEFT_EYEBROW_3, FaceKeypoint.LEFT_EYEBROW_2),
        Edge(FaceKeypoint.LEFT_EYEBROW_2, FaceKeypoint.LEFT_EYEBROW_1),
        Edge(FaceKeypoint.LEFT_EYEBROW_1, FaceKeypoint.LEFT_EYEBROW_0),
        Edge(FaceKeypoint.NOSE_BRIDGE_0, FaceKeypoint.NOSE_BRIDGE_1),
        Edge(FaceKeypoint.NOSE_BRIDGE_1, FaceKeypoint.NOSE_BRIDGE_2),
        Edge(FaceKeypoint.NOSE_BRIDGE_2, FaceKeypoint.NOSE_BRIDGE_3),
        Edge(FaceKeypoint.RIGHT_NOSE_BASE_1, FaceKeypoint.RIGHT_NOSE_BASE_0),
        Edge(FaceKeypoint.RIGHT_NOSE_BASE_0, FaceKeypoint.NOSE_BASE_CENTER),
        Edge(FaceKeypoint.NOSE_BASE_CENTER, FaceKeypoint.LEFT_NOSE_BASE_0),
        Edge(FaceKeypoint.LEFT_NOSE_BASE_0, FaceKeypoint.LEFT_NOSE_BASE_1),
        Edge(FaceKeypoint.NOSE_BRIDGE_3, FaceKeypoint.NOSE_BASE_CENTER),
        Edge(FaceKeypoint.RIGHT_EYE_OUTER_CORNER, FaceKeypoint.RIGHT_EYE_UPPER_OUTER),
        Edge(FaceKeypoint.RIGHT_EYE_UPPER_OUTER, FaceKeypoint.RIGHT_EYE_UPPER_INNER),
        Edge(FaceKeypoint.RIGHT_EYE_UPPER_INNER, FaceKeypoint.RIGHT_EYE_INNER_CORNER),
        Edge(FaceKeypoint.RIGHT_EYE_INNER_CORNER, FaceKeypoint.RIGHT_EYE_LOWER_INNER),
        Edge(FaceKeypoint.RIGHT_EYE_LOWER_INNER, FaceKeypoint.RIGHT_EYE_LOWER_OUTER),
        Edge(FaceKeypoint.RIGHT_EYE_LOWER_OUTER, FaceKeypoint.RIGHT_EYE_OUTER_CORNER),
        Edge(FaceKeypoint.LEFT_EYE_INNER_CORNER, FaceKeypoint.LEFT_EYE_UPPER_INNER),
        Edge(FaceKeypoint.LEFT_EYE_UPPER_INNER, FaceKeypoint.LEFT_EYE_UPPER_OUTER),
        Edge(FaceKeypoint.LEFT_EYE_UPPER_OUTER, FaceKeypoint.LEFT_EYE_OUTER_CORNER),
        Edge(FaceKeypoint.LEFT_EYE_OUTER_CORNER, FaceKeypoint.LEFT_EYE_LOWER_OUTER),
        Edge(FaceKeypoint.LEFT_EYE_LOWER_OUTER, FaceKeypoint.LEFT_EYE_LOWER_INNER),
        Edge(FaceKeypoint.LEFT_EYE_LOWER_INNER, FaceKeypoint.LEFT_EYE_INNER_CORNER),
        Edge(FaceKeypoint.RIGHT_OUTER_LIP_CORNER, FaceKeypoint.RIGHT_OUTER_UPPER_LIP_1),
        Edge(FaceKeypoint.RIGHT_OUTER_UPPER_LIP_1, FaceKeypoint.RIGHT_OUTER_UPPER_LIP_0),
        Edge(FaceKeypoint.RIGHT_OUTER_UPPER_LIP_0, FaceKeypoint.OUTER_UPPER_LIP_CENTER),
        Edge(FaceKeypoint.OUTER_UPPER_LIP_CENTER, FaceKeypoint.LEFT_OUTER_UPPER_LIP_0),
        Edge(FaceKeypoint.LEFT_OUTER_UPPER_LIP_0, FaceKeypoint.LEFT_OUTER_UPPER_LIP_1),
        Edge(FaceKeypoint.LEFT_OUTER_UPPER_LIP_1, FaceKeypoint.LEFT_OUTER_LIP_CORNER),
        Edge(FaceKeypoint.LEFT_OUTER_LIP_CORNER, FaceKeypoint.LEFT_OUTER_LOWER_LIP_1),
        Edge(FaceKeypoint.LEFT_OUTER_LOWER_LIP_1, FaceKeypoint.LEFT_OUTER_LOWER_LIP_0),
        Edge(FaceKeypoint.LEFT_OUTER_LOWER_LIP_0, FaceKeypoint.OUTER_LOWER_LIP_CENTER),
        Edge(FaceKeypoint.OUTER_LOWER_LIP_CENTER, FaceKeypoint.RIGHT_OUTER_LOWER_LIP_0),
        Edge(FaceKeypoint.RIGHT_OUTER_LOWER_LIP_0, FaceKeypoint.RIGHT_OUTER_LOWER_LIP_1),
        Edge(FaceKeypoint.RIGHT_OUTER_LOWER_LIP_1, FaceKeypoint.RIGHT_OUTER_LIP_CORNER),
        Edge(FaceKeypoint.RIGHT_INNER_LIP_CORNER, FaceKeypoint.RIGHT_INNER_UPPER_LIP),
        Edge(FaceKeypoint.RIGHT_INNER_UPPER_LIP, FaceKeypoint.INNER_UPPER_LIP_CENTER),
        Edge(FaceKeypoint.INNER_UPPER_LIP_CENTER, FaceKeypoint.LEFT_INNER_UPPER_LIP),
        Edge(FaceKeypoint.LEFT_INNER_UPPER_LIP, FaceKeypoint.LEFT_INNER_LIP_CORNER),
        Edge(FaceKeypoint.LEFT_INNER_LIP_CORNER, FaceKeypoint.LEFT_INNER_LOWER_LIP),
        Edge(FaceKeypoint.LEFT_INNER_LOWER_LIP, FaceKeypoint.INNER_LOWER_LIP_CENTER),
        Edge(FaceKeypoint.INNER_LOWER_LIP_CENTER, FaceKeypoint.RIGHT_INNER_LOWER_LIP),
        Edge(FaceKeypoint.RIGHT_INNER_LOWER_LIP, FaceKeypoint.RIGHT_INNER_LIP_CORNER),
    ),
    groups={
        BodyPart.FACE: KeypointGroup(
            subparts=(
                BodyPart.JAWLINE,
                BodyPart.RIGHT_EYEBROW,
                BodyPart.LEFT_EYEBROW,
                BodyPart.NOSE,
                BodyPart.RIGHT_EYE,
                BodyPart.LEFT_EYE,
                BodyPart.MOUTH,
            )
        ),
        BodyPart.JAWLINE: KeypointGroup(
            keypoints=(
                FaceKeypoint.RIGHT_JAW_0,
                FaceKeypoint.RIGHT_JAW_1,
                FaceKeypoint.RIGHT_JAW_2,
                FaceKeypoint.RIGHT_JAW_3,
                FaceKeypoint.RIGHT_JAW_4,
                FaceKeypoint.RIGHT_JAW_5,
                FaceKeypoint.RIGHT_JAW_6,
                FaceKeypoint.RIGHT_JAW_7,
                FaceKeypoint.CHIN,
                FaceKeypoint.LEFT_JAW_7,
                FaceKeypoint.LEFT_JAW_6,
                FaceKeypoint.LEFT_JAW_5,
                FaceKeypoint.LEFT_JAW_4,
                FaceKeypoint.LEFT_JAW_3,
                FaceKeypoint.LEFT_JAW_2,
                FaceKeypoint.LEFT_JAW_1,
                FaceKeypoint.LEFT_JAW_0,
            )
        ),
        BodyPart.RIGHT_EYEBROW: KeypointGroup(
            keypoints=(
                FaceKeypoint.RIGHT_EYEBROW_0,
                FaceKeypoint.RIGHT_EYEBROW_1,
                FaceKeypoint.RIGHT_EYEBROW_2,
                FaceKeypoint.RIGHT_EYEBROW_3,
                FaceKeypoint.RIGHT_EYEBROW_4,
            )
        ),
        BodyPart.LEFT_EYEBROW: KeypointGroup(
            keypoints=(
                FaceKeypoint.LEFT_EYEBROW_4,
                FaceKeypoint.LEFT_EYEBROW_3,
                FaceKeypoint.LEFT_EYEBROW_2,
                FaceKeypoint.LEFT_EYEBROW_1,
                FaceKeypoint.LEFT_EYEBROW_0,
            )
        ),
        BodyPart.NOSE: KeypointGroup(
            keypoints=(
                FaceKeypoint.NOSE_BRIDGE_0,
                FaceKeypoint.NOSE_BRIDGE_1,
                FaceKeypoint.NOSE_BRIDGE_2,
                FaceKeypoint.NOSE_BRIDGE_3,
                FaceKeypoint.RIGHT_NOSE_BASE_1,
                FaceKeypoint.RIGHT_NOSE_BASE_0,
                FaceKeypoint.NOSE_BASE_CENTER,
                FaceKeypoint.LEFT_NOSE_BASE_0,
                FaceKeypoint.LEFT_NOSE_BASE_1,
            )
        ),
        BodyPart.RIGHT_EYE: KeypointGroup(
            keypoints=(
                FaceKeypoint.RIGHT_EYE_OUTER_CORNER,
                FaceKeypoint.RIGHT_EYE_UPPER_OUTER,
                FaceKeypoint.RIGHT_EYE_UPPER_INNER,
                FaceKeypoint.RIGHT_EYE_INNER_CORNER,
                FaceKeypoint.RIGHT_EYE_LOWER_INNER,
                FaceKeypoint.RIGHT_EYE_LOWER_OUTER,
            )
        ),
        BodyPart.LEFT_EYE: KeypointGroup(
            keypoints=(
                FaceKeypoint.LEFT_EYE_INNER_CORNER,
                FaceKeypoint.LEFT_EYE_UPPER_INNER,
                FaceKeypoint.LEFT_EYE_UPPER_OUTER,
                FaceKeypoint.LEFT_EYE_OUTER_CORNER,
                FaceKeypoint.LEFT_EYE_LOWER_OUTER,
                FaceKeypoint.LEFT_EYE_LOWER_INNER,
            )
        ),
        BodyPart.MOUTH: KeypointGroup(
            keypoints=(
                FaceKeypoint.RIGHT_OUTER_LIP_CORNER,
                FaceKeypoint.RIGHT_OUTER_UPPER_LIP_1,
                FaceKeypoint.RIGHT_OUTER_UPPER_LIP_0,
                FaceKeypoint.OUTER_UPPER_LIP_CENTER,
                FaceKeypoint.LEFT_OUTER_UPPER_LIP_0,
                FaceKeypoint.LEFT_OUTER_UPPER_LIP_1,
                FaceKeypoint.LEFT_OUTER_LIP_CORNER,
                FaceKeypoint.LEFT_OUTER_LOWER_LIP_1,
                FaceKeypoint.LEFT_OUTER_LOWER_LIP_0,
                FaceKeypoint.OUTER_LOWER_LIP_CENTER,
                FaceKeypoint.RIGHT_OUTER_LOWER_LIP_0,
                FaceKeypoint.RIGHT_OUTER_LOWER_LIP_1,
                FaceKeypoint.RIGHT_INNER_LIP_CORNER,
                FaceKeypoint.RIGHT_INNER_UPPER_LIP,
                FaceKeypoint.INNER_UPPER_LIP_CENTER,
                FaceKeypoint.LEFT_INNER_UPPER_LIP,
                FaceKeypoint.LEFT_INNER_LIP_CORNER,
                FaceKeypoint.LEFT_INNER_LOWER_LIP,
                FaceKeypoint.INNER_LOWER_LIP_CENTER,
                FaceKeypoint.RIGHT_INNER_LOWER_LIP,
            )
        ),
    },
    reference=(
        "mmpose configs/_base_/datasets/coco_wholebody_face.py (keypoint order, swap pairs); "
        + "edges defined by this package"
    ),
)
