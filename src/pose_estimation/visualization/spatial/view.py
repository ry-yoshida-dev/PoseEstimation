from __future__ import annotations

import math
from dataclasses import dataclass

from color.container import Hex


@dataclass(frozen=True, kw_only=True)
class SpatialView:
    """
    From where and how large the 3D visualizer shows a scene.

    The distance is chosen so that every person fits, whatever the angles, so images of a scene seen from increasing
    azimuths make a turntable video without changes of scale.

    Attributes
    ----------
    azimuth_degrees : float
        Angle the viewer moves around the persons: 0 looks along the camera's axis, 90 from the right of the camera, 180
        from behind.
    elevation_degrees : float
        Angle the viewer looks down from; 90 looks from straight above.
    field_of_view_degrees : float
        Opening angle of the view across the shorter side of the image; small angles show little perspective.
    width : int
        Width of the image in pixels.
    height : int
        Height of the image in pixels.
    background_color : Hex
        Color of the background.
    is_floor_drawn : bool
        Whether a grid is drawn at the height of the lowest keypoint.
    floor_color : Hex
        Color of the grid lines.

    Raises
    ------
    ValueError
        If an angle is not finite, the elevation is outside ``[-90, 90]``, the field of view outside ``(0, 180)``, or a
        side is not positive.
    """

    azimuth_degrees: float = 30.0
    elevation_degrees: float = 12.0
    field_of_view_degrees: float = 30.0
    width: int = 800
    height: int = 800
    background_color: Hex = Hex(value="#12161f")
    is_floor_drawn: bool = True
    floor_color: Hex = Hex(value="#46536b")

    def __post_init__(self) -> None:
        if not math.isfinite(self.azimuth_degrees):
            raise ValueError(f"azimuth_degrees must be finite. got {self.azimuth_degrees}")
        if not -90.0 <= self.elevation_degrees <= 90.0:
            raise ValueError(f"elevation_degrees must be in [-90, 90]. got {self.elevation_degrees}")
        if not 0.0 < self.field_of_view_degrees < 180.0:
            raise ValueError(f"field_of_view_degrees must be in (0, 180). got {self.field_of_view_degrees}")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"the image size must be positive. got {self.width}x{self.height}")
