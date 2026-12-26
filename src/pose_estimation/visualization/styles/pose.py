from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from color import CategoricalPalette, ColorContainer, ColorType, PalettePreset, ReadableTextColor
from color.container import Hex
from image_drawing import BoxLabelPlacement

from ...keypoints import BodyPart, EdgeSidePolicy
from .box_shape import BoxShape
from .color_mode import ColorMode
from .confidence_opacity import ConfidenceOpacity
from .part_scale import PartScale
from .person_label import PersonLabel
from .reference_length import ReferenceLength
from .side_palette import SidePalette
from .size_reference import SizeReference
from .size_rule import SizeRule

DEFAULT_PALETTE: CategoricalPalette = CategoricalPalette.from_preset(PalettePreset.BRIGHT)
"""``color.PalettePreset.BRIGHT``: vivid, mutually distinct colors for persons, body parts and boxes, which read well
on dark outlines."""


@dataclass(frozen=True)
class PoseStyle:
    """
    Appearance of skeletons drawn by :class:`PoseVisualizer`, independent of the image resolution.

    Every size is a :class:`SizeRule`: a ratio of the reference length chosen by ``size_reference`` (by default
    each person's diagonal), clamped to pixel bounds. Edges are drawn over a darker, wider outline and joints over a
    darker, larger disc, so skeletons stand out on bright and dark backgrounds alike. Keypoints fade with their
    score as ``confidence_opacity`` describes.

    Attributes
    ----------
    color_mode : ColorMode
        What decides the color of edges and joints.
    side_palette : SidePalette
        Colors of the left side, right side and midline for ``ColorMode.BY_SIDE``.
    palette : color.CategoricalPalette
        Colors cycled through for ``BY_INSTANCE`` and ``BY_BODY_PART``, and for boxes without ``box_color``: a track
        id or body part keeps its color across frames.
    edge_side_policy : EdgeSidePolicy
        Side of edges between the midline and one side.
    size_reference : SizeReference
        Length the sizes are proportional to.
    line_width : SizeRule
        Width of the skeleton edges.
    joint_radius : SizeRule
        Radius of the joints.
    outline_width : SizeRule
        Width of the outline around edges and joints, on each side.
    outline_color : ColorContainer[ColorType] | None
        Color of the outline, or None to draw none.
    outline_opacity : float
        Weight of the outline in ``[0, 1]``.
    part_scales : tuple[PartScale, ...]
        Size factors of body parts, such as thinner hands and face in whole-body layouts.
    confidence_opacity : ConfidenceOpacity
        Which keypoints are drawn and how opaque.
    is_box_drawn : bool
        Whether each person's box is drawn; persons without a box get the box of their drawn keypoints, widened by
        ``box_padding``.
    box_shape : BoxShape
        Full rectangles or corner brackets.
    box_corner_length : float
        Length of each corner bracket as a fraction of the box's shorter side, for ``BoxShape.CORNERS``.
    box_thickness : SizeRule
        Width of the box lines.
    box_fill_opacity : float
        Weight of the box fill in ``[0, 1]``; 0 fills nothing.
    box_color : ColorContainer[ColorType] | None
        Color of every box and label plate, or None for one palette color per person.
    box_padding : float
        Margin added around keypoint boxes on every side, as a fraction of the reference length.
    person_label : PersonLabel
        Text drawn above each box when the caller passes no labels.
    label_size : SizeRule
        Font size of the labels.
    label_font_path : pathlib.Path | None
        Font file for the labels, or None for Pillow's bundled font, which has no CJK glyphs.
    label_text_color : ColorContainer[ColorType] | None
        Text color of every label, or None to choose ``readable_text_color``'s dark or light color per plate.
    readable_text_color : color.ReadableTextColor
        Dark and light label text, chosen per plate by WCAG contrast.
    label_placement : image_drawing.BoxLabelPlacement
        Positions around each box a label may take, and how labels avoid each other; by default greedily, the most
        confident person first.
    label_plate_opacity : float
        Weight of the label plates in ``[0, 1]``.

    Raises
    ------
    ValueError
        If an opacity is outside ``[0, 1]``, ``box_corner_length`` is outside ``(0, 0.5]``,
        ``box_padding`` is negative or a part is scaled twice.
    """

    color_mode: ColorMode = ColorMode.BY_SIDE
    side_palette: SidePalette = SidePalette()
    palette: CategoricalPalette = DEFAULT_PALETTE
    edge_side_policy: EdgeSidePolicy = EdgeSidePolicy.LATERAL_PRIORITY
    size_reference: SizeReference = SizeReference()
    line_width: SizeRule = SizeRule(ratio=0.013, minimum=1.0, maximum=48.0)
    joint_radius: SizeRule = SizeRule(ratio=0.0105, minimum=0.75, maximum=40.0)
    outline_width: SizeRule = SizeRule(ratio=0.0035, minimum=0.0, maximum=12.0)
    outline_color: ColorContainer[ColorType] | None = Hex(value="#0b0e14")
    outline_opacity: float = 0.8
    part_scales: tuple[PartScale, ...] = (
        PartScale(BodyPart.HEAD, 0.6),
        PartScale(BodyPart.HANDS, 0.35),
        PartScale(BodyPart.FEET, 0.6),
        PartScale(BodyPart.FACE, 0.2),
    )
    confidence_opacity: ConfidenceOpacity = ConfidenceOpacity()
    is_box_drawn: bool = False
    box_shape: BoxShape = BoxShape.CORNERS
    box_corner_length: float = 0.2
    box_thickness: SizeRule = SizeRule(ratio=0.005, minimum=1.0, maximum=16.0)
    box_fill_opacity: float = 0.06
    box_color: ColorContainer[ColorType] | None = None
    box_padding: float = 0.04
    person_label: PersonLabel = PersonLabel.NONE
    label_size: SizeRule = SizeRule(ratio=0.035, minimum=11.0, maximum=72.0)
    label_font_path: Path | None = None
    label_text_color: ColorContainer[ColorType] | None = None
    label_plate_opacity: float = 0.85
    readable_text_color: ReadableTextColor = ReadableTextColor()
    label_placement: BoxLabelPlacement = BoxLabelPlacement()

    def __post_init__(self) -> None:
        for name, opacity in (
            ("outline_opacity", self.outline_opacity),
            ("box_fill_opacity", self.box_fill_opacity),
            ("label_plate_opacity", self.label_plate_opacity),
        ):
            if not 0.0 <= opacity <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]. got {opacity}")
        if not 0.0 < self.box_corner_length <= 0.5:
            raise ValueError(f"box_corner_length must be in (0, 0.5]. got {self.box_corner_length}")
        if not (math.isfinite(self.box_padding) and self.box_padding >= 0.0):
            raise ValueError(f"box_padding must be non-negative and finite. got {self.box_padding}")
        parts: list[BodyPart] = [part_scale.part for part_scale in self.part_scales]
        if len(set(parts)) != len(parts):
            raise ValueError(f"part_scales scales a body part twice: {parts}.")

    @classmethod
    def tracking(cls) -> PoseStyle:
        """
        Preset for multi-person tracking: one color per track, corner boxes and track id labels.

        Returns
        -------
        PoseStyle
            The preset.
        """
        return cls(color_mode=ColorMode.BY_INSTANCE, is_box_drawn=True, person_label=PersonLabel.TRACK_ID)

    @classmethod
    def uniform(cls) -> PoseStyle:
        """
        Preset sizing every person from the image diagonal, so near and far persons get the same line width.

        Returns
        -------
        PoseStyle
            The preset.
        """
        return cls(size_reference=SizeReference(kind=ReferenceLength.IMAGE_DIAGONAL))

    @classmethod
    def flat(cls) -> PoseStyle:
        """
        Preset without outlines or confidence fading, for plots and debugging.

        Returns
        -------
        PoseStyle
            The preset.
        """
        return cls(outline_color=None, confidence_opacity=ConfidenceOpacity(minimum_opacity=1.0))
