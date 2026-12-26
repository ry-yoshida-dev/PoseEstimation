from __future__ import annotations

from dataclasses import dataclass

from color import ColorContainer, ColorType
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
    left : ColorContainer[ColorType]
        Color of the subject's left side.
    right : ColorContainer[ColorType]
        Color of the subject's right side.
    center : ColorContainer[ColorType]
        Color of the midline.
    """

    left: ColorContainer[ColorType] = Hex(value="#33d1ff")
    right: ColorContainer[ColorType] = Hex(value="#ff6b5b")
    center: ColorContainer[ColorType] = Hex(value="#ffd166")

    def color_of(self, side: Side) -> ColorContainer[ColorType]:
        """
        Look up the color of one side.

        Parameters
        ----------
        side : Side
            The side.

        Returns
        -------
        ColorContainer[ColorType]
            Its color.
        """
        match side:
            case Side.LEFT:
                return self.left
            case Side.RIGHT:
                return self.right
            case Side.CENTER:
                return self.center
