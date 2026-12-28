from __future__ import annotations

from collections.abc import Sequence
from enum import Enum

from .lateral_name_parser import LateralNameParser
from .side import Side


class BodyPart(Enum):
    """
    Names, such as ``right_arm``, by which users choose the keypoints an estimator returns or a pose selects.

    Each layout maps the parts it can express to its own keypoints and nests them (right arm within arms within the
    upper body within the body), so generic code asks any layout for ``BodyPart.RIGHT_ARM`` without knowing its
    indices. Sides and mirrors follow :class:`LateralNameParser`, from the subject's perspective. Face parts are the
    68-point facial landmark contours; hand parts the fingers of a standalone 21-point hand.

    Attributes
    ----------
    BODY : str
        Every keypoint of a body layout.
    UPPER_BODY : str
        Head, arms and hands, with the neck or thorax where the layout has them.
    LOWER_BODY : str
        Legs and feet, with the pelvis where the layout has it.
    HEAD : str
        Head keypoints, including the face landmarks of whole-body layouts.
    TORSO : str
        Shoulders, hips and the midline joints between them.
    ARMS : str
        Both arms.
    LEFT_ARM : str
        Left shoulder, elbow and wrist.
    RIGHT_ARM : str
        Right shoulder, elbow and wrist.
    HANDS : str
        Both hands.
    LEFT_HAND : str
        Landmarks of the left hand.
    RIGHT_HAND : str
        Landmarks of the right hand.
    LEGS : str
        Both legs.
    LEFT_LEG : str
        Left hip, knee and ankle.
    RIGHT_LEG : str
        Right hip, knee and ankle.
    FEET : str
        Both feet.
    LEFT_FOOT : str
        Toes and heel of the left foot.
    RIGHT_FOOT : str
        Toes and heel of the right foot.
    FACE : str
        Facial landmarks.
    JAWLINE : str
        Face contour from ear to ear.
    LEFT_EYEBROW : str
        Left eyebrow.
    RIGHT_EYEBROW : str
        Right eyebrow.
    NOSE : str
        Nose bridge and base.
    LEFT_EYE : str
        Contour of the left eye.
    RIGHT_EYE : str
        Contour of the right eye.
    MOUTH : str
        Outer and inner lip contours.
    HAND : str
        Every landmark of a standalone hand.
    THUMB : str
        Thumb joints and tip.
    INDEX_FINGER : str
        Index finger joints and tip.
    MIDDLE_FINGER : str
        Middle finger joints and tip.
    RING_FINGER : str
        Ring finger joints and tip.
    LITTLE_FINGER : str
        Little finger joints and tip.
    """

    BODY = "body"
    UPPER_BODY = "upper_body"
    LOWER_BODY = "lower_body"
    HEAD = "head"
    TORSO = "torso"
    ARMS = "arms"
    LEFT_ARM = "left_arm"
    RIGHT_ARM = "right_arm"
    HANDS = "hands"
    LEFT_HAND = "left_hand"
    RIGHT_HAND = "right_hand"
    LEGS = "legs"
    LEFT_LEG = "left_leg"
    RIGHT_LEG = "right_leg"
    FEET = "feet"
    LEFT_FOOT = "left_foot"
    RIGHT_FOOT = "right_foot"
    FACE = "face"
    JAWLINE = "jawline"
    LEFT_EYEBROW = "left_eyebrow"
    RIGHT_EYEBROW = "right_eyebrow"
    NOSE = "nose"
    LEFT_EYE = "left_eye"
    RIGHT_EYE = "right_eye"
    MOUTH = "mouth"
    HAND = "hand"
    THUMB = "thumb"
    INDEX_FINGER = "index_finger"
    MIDDLE_FINGER = "middle_finger"
    RING_FINGER = "ring_finger"
    LITTLE_FINGER = "little_finger"

    @classmethod
    def from_names(cls, names: Sequence[str]) -> tuple[BodyPart, ...]:
        """
        Look up body parts by name, as a configuration or a command line writes them.

        Parameters
        ----------
        names : Sequence[str]
            Values of the members, such as ``("face", "right_hand")``.

        Returns
        -------
        tuple[BodyPart, ...]
            The parts, in the order of ``names``.

        Raises
        ------
        ValueError
            If a name is not a body part; the message lists the valid names.
        TypeError
            If ``names`` is one string instead of a list.
        """
        if isinstance(names, str):
            raise TypeError(f"body parts must be a list of names, such as [{names}]. got {names!r}")
        parts: dict[str, BodyPart] = {part.value: part for part in cls}
        unknown: list[str] = [name for name in names if name not in parts]
        if unknown:
            raise ValueError(f"unknown body parts {unknown}. valid names: {', '.join(parts)}")
        return tuple(parts[name] for name in names)

    @property
    def side(self) -> Side:
        """
        Side of the part, derived from its name.

        Returns
        -------
        Side
            ``LEFT`` or ``RIGHT`` for lateral parts, otherwise ``CENTER``.
        """
        return LateralNameParser.side_of(self.value)

    @property
    def mirrored(self) -> BodyPart:
        """
        Part on the other side of the body.

        Returns
        -------
        BodyPart
            ``RIGHT_ARM`` for ``LEFT_ARM`` and so on; midline parts are returned unchanged.
        """
        return BodyPart(LateralNameParser.mirror(self.value))
