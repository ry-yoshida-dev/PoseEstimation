from __future__ import annotations

from dataclasses import dataclass

from color.container import Hex

from ...keypoints import Side


@dataclass(frozen=True)
class SidePalette:
    """
    Colors of the subject's left side, right side and midline.

    The defaults are a cool cyan for the left, a warm coral for the right and a soft gold for the midline: the
    two sides contrast in hue as well as in lightness, so they stay apart for color-blind viewers too.

    Attributes
    ----------
    left : Hex
        Color of the subject's left side.
    right : Hex
        Color of the subject's right side.
    center : Hex
        Color of the midline.
    """

    left: Hex = Hex(value="#33d1ff")
    right: Hex = Hex(value="#ff6b5b")
    center: Hex = Hex(value="#ffd166")

    def color_of(self, side: Side) -> Hex:
        """
        Look up the color of one side.

        Parameters
        ----------
        side : Side
            The side.

        Returns
        -------
        Hex
            Its color.
        """
        match side:
            case Side.LEFT:
                return self.left
            case Side.RIGHT:
                return self.right
            case Side.CENTER:
                return self.center
