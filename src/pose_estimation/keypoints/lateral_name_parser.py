from __future__ import annotations

from .side import Side


class LateralNameParser:
    """
    Derives the side and the mirror image of a keypoint from its name, for layouts and the flip test.

    A snake_case name starting with ``left_`` or ``right_`` is on that side of the subject, and its mirror is the
    same name with the prefix swapped; every other name is on the midline and is its own mirror. Keypoint layouts
    and body parts follow this convention, so sides, flip pairs and mirrored groups are computed instead of being
    written as separate tables that could drift from the names.
    """

    LEFT_PREFIX: str = "left_"
    RIGHT_PREFIX: str = "right_"

    @classmethod
    def side_of(cls, name: str) -> Side:
        """
        Side named by a snake_case name.

        Parameters
        ----------
        name : str
            Lowercase snake_case name, such as ``"right_elbow"``.

        Returns
        -------
        Side
            ``LEFT`` or ``RIGHT`` for the matching prefix, otherwise ``CENTER``.
        """
        if name.startswith(cls.LEFT_PREFIX):
            return Side.LEFT
        if name.startswith(cls.RIGHT_PREFIX):
            return Side.RIGHT
        return Side.CENTER

    @classmethod
    def mirror(cls, name: str) -> str:
        """
        Name of the left-right mirror of a snake_case name.

        Parameters
        ----------
        name : str
            Lowercase snake_case name.

        Returns
        -------
        str
            The name with ``left_`` and ``right_`` swapped; midline names are returned unchanged.
        """
        match cls.side_of(name):
            case Side.LEFT:
                return cls.RIGHT_PREFIX + name.removeprefix(cls.LEFT_PREFIX)
            case Side.RIGHT:
                return cls.LEFT_PREFIX + name.removeprefix(cls.RIGHT_PREFIX)
            case Side.CENTER:
                return name
