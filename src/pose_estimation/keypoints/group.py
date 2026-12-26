from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from .body_part import BodyPart


@dataclass(frozen=True)
class KeypointGroup:
    """
    Definition of one body part in a layout: its own keypoints plus the parts nested in it.

    The members of the part are ``keypoints`` together with the members of every part in ``subparts``, resolved
    by the layout, so a hierarchy such as right arm within arms within upper body is written once.

    Parameters
    ----------
    keypoints : tuple[IntEnum, ...]
        Keypoints that belong to this part directly, as members of the layout's keypoint enum.
    subparts : tuple[BodyPart, ...]
        Parts of the same layout nested in this one.

    Raises
    ------
    ValueError
        If the group is empty or lists a keypoint or subpart twice.
    """

    keypoints: tuple[IntEnum, ...] = ()
    subparts: tuple[BodyPart, ...] = ()

    def __post_init__(self) -> None:
        if not self.keypoints and not self.subparts:
            raise ValueError("A keypoint group needs at least one keypoint or subpart.")
        if len(set(self.keypoints)) != len(self.keypoints):
            raise ValueError(f"A keypoint group lists a keypoint twice: {self.keypoints}.")
        if len(set(self.subparts)) != len(self.subparts):
            raise ValueError(f"A keypoint group lists a subpart twice: {self.subparts}.")
