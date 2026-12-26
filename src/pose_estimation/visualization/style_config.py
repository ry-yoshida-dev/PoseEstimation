from dataclasses import dataclass, field
from pathlib import Path

from color import PaletteConfig, PalettePreset, ReadableTextColorConfig
from color.container import Hex
from image_drawing.configs import BoxLabelPlacementConfig

from ..keypoints import BodyPart, EdgeSidePolicy
from .styles import (
    BoxShape,
    ColorMode,
    ConfidenceOpacity,
    PartScale,
    PersonLabel,
    PoseStyle,
    SidePalette,
    SizeReference,
    SizeRule,
)

_DEFAULT: PoseStyle = PoseStyle()


def _default_part_scales() -> dict[str, float]:
    return {part_scale.part.value: part_scale.scale for part_scale in _DEFAULT.part_scales}


@dataclass(frozen=True, kw_only=True)
class PoseStyleConfig:
    """
    ``PoseStyle`` in the shape of a configuration file section, built by any dataclass builder.

    The fields are those of ``PoseStyle``, with colors as ``#rrggbb`` strings, the side palette as three colors, part
    scales as a mapping from ``BodyPart`` values to factors, the font as a path string, and the palette, text colors
    and label placement as the configuration sections of ``color`` and ``image_drawing``, so a YAML section maps
    one-to-one onto them; the defaults are those of ``PoseStyle()``.

    Attributes
    ----------
    color_mode : ColorMode
        What decides the color of edges and joints.
    left_color : str
        Color of the subject's left side.
    right_color : str
        Color of the subject's right side.
    center_color : str
        Color of the midline.
    palette : color.PaletteConfig
        Palette of persons, body parts and boxes: a preset name or hex colors.
    edge_side_policy : EdgeSidePolicy
        Side of edges between the midline and one side.
    size_reference : SizeReference
        Length the sizes are proportional to.
    line_width : SizeRule
        Width of the skeleton edges.
    joint_radius : SizeRule
        Radius of the joints.
    outline_width : SizeRule
        Width of the outline around edges and joints.
    outline_color : str | None
        Color of the outline, or None to draw none.
    outline_opacity : float
        Weight of the outline.
    part_scales : dict[str, float]
        Size factors by ``BodyPart`` value, e.g. ``{"hands": 0.35}``.
    confidence_opacity : ConfidenceOpacity
        Which keypoints are drawn and how opaque.
    is_box_drawn : bool
        Whether each person's box is drawn.
    box_shape : BoxShape
        Full rectangles or corner brackets.
    box_corner_length : float
        Length of each corner bracket relative to the box's shorter side.
    box_thickness : SizeRule
        Width of the box lines.
    box_fill_opacity : float
        Weight of the box fill.
    box_color : str | None
        Color of every box and label plate, or None for one palette color per person.
    box_padding : float
        Margin around keypoint boxes relative to the reference length.
    person_label : PersonLabel
        Text drawn above each box when the caller passes no labels.
    label_size : SizeRule
        Font size of the labels.
    label_font_path : str | None
        Font file of the labels, or None for Pillow's bundled font.
    label_text_color : str | None
        Text color of every label, or None to choose by contrast.
    label_plate_opacity : float
        Weight of the label plates.
    readable_text_color : color.ReadableTextColorConfig
        Dark and light label text, chosen per plate by contrast.
    label_placement : image_drawing.configs.BoxLabelPlacementConfig
        Positions around each box a label may take, and how labels avoid each other.

    Raises
    ------
    ValueError
        If a color is not a ``#rrggbb`` string, a body part is unknown, or ``PoseStyle`` refuses a value.
    """

    color_mode: ColorMode = _DEFAULT.color_mode
    left_color: str = "#33d1ff"
    right_color: str = "#ff6b5b"
    center_color: str = "#ffd166"
    palette: PaletteConfig = PaletteConfig(preset=PalettePreset.BRIGHT)
    edge_side_policy: EdgeSidePolicy = _DEFAULT.edge_side_policy
    size_reference: SizeReference = _DEFAULT.size_reference
    line_width: SizeRule = _DEFAULT.line_width
    joint_radius: SizeRule = _DEFAULT.joint_radius
    outline_width: SizeRule = _DEFAULT.outline_width
    outline_color: str | None = "#0b0e14"
    outline_opacity: float = _DEFAULT.outline_opacity
    part_scales: dict[str, float] = field(default_factory=_default_part_scales)
    confidence_opacity: ConfidenceOpacity = _DEFAULT.confidence_opacity
    is_box_drawn: bool = _DEFAULT.is_box_drawn
    box_shape: BoxShape = _DEFAULT.box_shape
    box_corner_length: float = _DEFAULT.box_corner_length
    box_thickness: SizeRule = _DEFAULT.box_thickness
    box_fill_opacity: float = _DEFAULT.box_fill_opacity
    box_color: str | None = None
    box_padding: float = _DEFAULT.box_padding
    person_label: PersonLabel = _DEFAULT.person_label
    label_size: SizeRule = _DEFAULT.label_size
    label_font_path: str | None = None
    label_text_color: str | None = None
    label_plate_opacity: float = _DEFAULT.label_plate_opacity
    readable_text_color: ReadableTextColorConfig = ReadableTextColorConfig()
    label_placement: BoxLabelPlacementConfig = BoxLabelPlacementConfig()

    def __post_init__(self) -> None:
        _ = self.to_style()

    def to_style(self) -> PoseStyle:
        """
        Build the style of this configuration.

        Returns
        -------
        PoseStyle
            The style.
        """
        return PoseStyle(
            color_mode=self.color_mode,
            side_palette=SidePalette(
                left=Hex(value=self.left_color), right=Hex(value=self.right_color), center=Hex(value=self.center_color)
            ),
            palette=self.palette.build(),
            edge_side_policy=self.edge_side_policy,
            size_reference=self.size_reference,
            line_width=self.line_width,
            joint_radius=self.joint_radius,
            outline_width=self.outline_width,
            outline_color=None if self.outline_color is None else Hex(value=self.outline_color),
            outline_opacity=self.outline_opacity,
            part_scales=tuple(PartScale(BodyPart(part), scale) for part, scale in self.part_scales.items()),
            confidence_opacity=self.confidence_opacity,
            is_box_drawn=self.is_box_drawn,
            box_shape=self.box_shape,
            box_corner_length=self.box_corner_length,
            box_thickness=self.box_thickness,
            box_fill_opacity=self.box_fill_opacity,
            box_color=None if self.box_color is None else Hex(value=self.box_color),
            box_padding=self.box_padding,
            person_label=self.person_label,
            label_size=self.label_size,
            label_font_path=None if self.label_font_path is None else Path(self.label_font_path),
            label_text_color=None if self.label_text_color is None else Hex(value=self.label_text_color),
            label_plate_opacity=self.label_plate_opacity,
            readable_text_color=self.readable_text_color.build(),
            label_placement=self.label_placement.build(),
        )
