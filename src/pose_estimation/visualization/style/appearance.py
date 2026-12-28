from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from color import CategoricalPalette, PalettePreset, TextColorChooser
from color.container import Hex
from image_drawing import BoxLabelPlacement, BoxShape

from ...keypoints import EdgeSidePolicy
from .color_mode import ColorMode
from .confidence_opacity import ConfidenceOpacity
from .confidence_palette import ConfidencePalette
from .part_scales import PartScales
from .person_label import PersonLabel
from .side_palette import SidePalette
from .size_rule import SizeRule


@dataclass(frozen=True)
class PoseStyle:
    """
    Appearance of skeletons drawn by :class:`PoseVisualizer`, independent of the image resolution.

    Every size is a :class:`SizeRule`: a ratio of a reference length, by default each person's diagonal, clamped to
    pixel bounds, so near and far persons get proportionally thick skeletons. Edges are drawn over a darker, wider
    outline and joints over a darker, larger disc, so skeletons stand out on bright and dark backgrounds alike.
    Joints tell their score by color, and edges fade with it as ``confidence_opacity`` describes. Every field maps
    one-to-one onto a key of a configuration section, with colors written as ``{value: '#rrggbb'}``.

    Attributes
    ----------
    color_mode : ColorMode
        What decides the color of edges, and of joints unless ``is_joint_colored_by_confidence``.
    is_joint_colored_by_confidence : bool
        Whether joints take the ``confidence_palette`` color of their score, opaque and over all edges, instead of
        the ``color_mode`` color, fading like the edges.
    confidence_palette : ConfidencePalette
        Colors of the scores for ``is_joint_colored_by_confidence``.
    side_palette : SidePalette
        Colors of the left side, right side and midline for ``ColorMode.BY_SIDE``.
    palette : color.CategoricalPalette
        Colors cycled through for ``BY_INSTANCE``, ``BY_BODY_PART`` and boxes unless ``is_box_color_fixed``: a track
        id or body part keeps its color across frames.
    edge_side_policy : EdgeSidePolicy
        Side of edges between the midline and one side.
    image_reference_share : float | None
        None makes sizes proportional to each person: the diagonal of its box, or of the tight box around its drawn
        keypoints when it has none. A number makes them the same for everybody: proportional to this share of the image
        diagonal, the size of a typical person relative to the image, such as 0.5.
    line_width : SizeRule
        Width of the skeleton edges.
    joint_radius : SizeRule
        Radius of the joints.
    outline_width : SizeRule
        Width of the outline around edges and joints, on each side.
    outline_color : Hex
        Color of the outline.
    outline_opacity : float
        Weight of the outline in ``[0, 1]``; 0 draws none.
    part_scales : PartScales
        Size factors of head, hands, feet and face, thinner than the body in whole-body layouts.
    confidence_opacity : ConfidenceOpacity
        Which keypoints are drawn, and how opaque edges and joints not colored by confidence are.
    is_box_drawn : bool
        Whether each person's box is drawn; persons without a box get the box of their drawn keypoints, widened by
        ``box_padding``.
    box_shape : image_drawing.BoxShape
        Full rectangles or corner brackets.
    box_corner_length : float
        Length of each corner bracket as a fraction of the drawn outline's shorter side, for ``BoxShape.CORNERS``.
    box_thickness : SizeRule
        Width of the box lines.
    box_fill_opacity : float
        Weight of the box fill in ``[0, 1]``; 0 fills nothing.
    is_box_color_fixed : bool
        Whether every box and label plate has ``box_color`` instead of one ``palette`` color per person.
    box_color : Hex
        Color of every box and label plate when ``is_box_color_fixed``.
    box_padding : float
        Margin added around keypoint boxes on every side, as a fraction of the reference length.
    person_label : PersonLabel
        Text drawn above each box when the caller passes no labels.
    label_size : SizeRule
        Font size of the labels.
    label_font_path : str | None
        Font file for the labels, or None for Pillow's bundled font, which has no CJK glyphs.
    readable_text_color : color.TextColorChooser
        Dark and light label text, chosen per plate by WCAG contrast; the same color twice fixes it.
    label_placement : image_drawing.BoxLabelPlacement
        Positions around each box a label may take, and how labels avoid each other; by default greedily, the most
        confident person first.
    label_plate_opacity : float
        Weight of the label plates in ``[0, 1]``.

    Raises
    ------
    ValueError
        If an opacity is outside ``[0, 1]``, ``box_corner_length`` is outside ``(0, 0.5]``,
        ``box_padding`` is negative or ``image_reference_share`` is not positive.
    FileNotFoundError
        If ``label_font_path`` does not exist.
    """

    color_mode: ColorMode = ColorMode.BY_SIDE
    is_joint_colored_by_confidence: bool = True
    confidence_palette: ConfidencePalette = ConfidencePalette()
    side_palette: SidePalette = SidePalette()
    palette: CategoricalPalette = field(default_factory=lambda: CategoricalPalette.from_preset(PalettePreset.BRIGHT))
    edge_side_policy: EdgeSidePolicy = EdgeSidePolicy.LATERAL_PRIORITY
    image_reference_share: float | None = None
    line_width: SizeRule = SizeRule(ratio=0.013, minimum=1.0, maximum=48.0)
    joint_radius: SizeRule = SizeRule(ratio=0.0105, minimum=0.75, maximum=40.0)
    outline_width: SizeRule = SizeRule(ratio=0.0035, minimum=0.0, maximum=12.0)
    outline_color: Hex = Hex(value="#0b0e14")
    outline_opacity: float = 0.8
    part_scales: PartScales = PartScales()
    confidence_opacity: ConfidenceOpacity = ConfidenceOpacity()
    is_box_drawn: bool = False
    box_shape: BoxShape = BoxShape.CORNERS
    box_corner_length: float = 0.2
    box_thickness: SizeRule = SizeRule(ratio=0.005, minimum=1.0, maximum=16.0)
    box_fill_opacity: float = 0.06
    is_box_color_fixed: bool = False
    box_color: Hex = Hex(value="#ffffff")
    box_padding: float = 0.04
    person_label: PersonLabel = PersonLabel.NONE
    label_size: SizeRule = SizeRule(ratio=0.035, minimum=11.0, maximum=72.0)
    label_font_path: str | None = None
    label_plate_opacity: float = 0.85
    readable_text_color: TextColorChooser = TextColorChooser()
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
        share: float | None = self.image_reference_share
        if share is not None and not (math.isfinite(share) and share > 0.0):
            raise ValueError(f"image_reference_share must be positive and finite. got {share}")
        if self.label_font_path is not None and not Path(self.label_font_path).is_file():
            raise FileNotFoundError(f"font file not found: {self.label_font_path}")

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
