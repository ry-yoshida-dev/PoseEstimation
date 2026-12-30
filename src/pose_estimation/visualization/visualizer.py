from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import overload

import numpy as np
from array_type import BoolArray, FloatArray, IndexArray, Int64Array, IntegerArray, UInt8Array
from color import CategoricalPalette
from geometry.planar import Boxes2D
from image_drawing import (
    BoxStyle,
    Canvas,
    ChannelOrder,
    Drawer,
    DrawingBackend,
    FreeTypeTextRasterizer,
    LabelPlateStyle,
    LabelStyle,
    LabelTextStyle,
    LineStyle,
    PointStyle,
)
from PIL import Image

from ..coordinates import ImageCoordinateSpace
from ..results import PoseResult
from .person_geometry import PersonGeometry
from .skeleton import Skeleton
from .style import PersonLabel, PoseStyle


@dataclass(frozen=True)
class PoseVisualizer:
    """
    Draws 2D poses of any keypoint layout on images, looking the same at every resolution.

    Line widths, joint radii, outlines, boxes and labels are ratios of a reference length (by default each
    person's diagonal), so a scene rendered at 640 x 480 and at 2560 x 1920 differs only in scale. Edges are colored
    by body side, person or body part and fade with the keypoint scores; joints are drawn over them in the color of
    their score, unless the style colors them like the edges. Both have a dark outline for contrast; keypoints below
    the visibility threshold are left out with their edges. Hands and face of whole-body layouts are drawn finer.
    Everything comes from the layout's data, so every layout works. Poses with relative depths are drawn from back to
    front, so an arm before the body covers it.

    Poses are mapped from their space's image size onto the image drawn on, so poses estimated on a resized input
    can be drawn on the original frame.

    Attributes
    ----------
    style : PoseStyle
        Appearance of the poses.
    backend : DrawingBackend | Drawer
        Rasterizing backend by name, or a configured drawer; Pillow's supersampling anti-aliases by default.
    """

    style: PoseStyle = field(default_factory=PoseStyle)
    backend: DrawingBackend | Drawer = DrawingBackend.PILLOW
    _drawer: Drawer = field(init=False, repr=False)

    def __post_init__(self) -> None:
        drawer: Drawer = self.backend if isinstance(self.backend, Drawer) else self.backend.create_drawer()
        object.__setattr__(self, "_drawer", drawer)

    @property
    def drawer(self) -> Drawer:
        """
        Backend rasterizing the shapes.

        Returns
        -------
        Drawer
            The drawer.
        """
        return self._drawer

    @overload
    def draw(
        self,
        image: Image.Image,
        poses: PoseResult[ImageCoordinateSpace],
        *,
        channel_order: None = None,
        boxes: Boxes2D[FloatArray] | None = None,
        labels: Sequence[str] | None = None,
    ) -> Image.Image: ...

    @overload
    def draw(
        self,
        image: UInt8Array,
        poses: PoseResult[ImageCoordinateSpace],
        *,
        channel_order: ChannelOrder,
        boxes: Boxes2D[FloatArray] | None = None,
        labels: Sequence[str] | None = None,
    ) -> UInt8Array: ...

    def draw(
        self,
        image: Image.Image | UInt8Array,
        poses: PoseResult[ImageCoordinateSpace],
        *,
        channel_order: ChannelOrder | None = None,
        boxes: Boxes2D[FloatArray] | None = None,
        labels: Sequence[str] | None = None,
    ) -> Image.Image | UInt8Array:
        """
        Draw poses on a copy of an image.

        Parameters
        ----------
        image : PIL.Image.Image | UInt8Array
            PIL image in mode ``RGB``, or ``uint8`` array of shape (H, W, 3); it is not modified.
        poses : PoseResult[ImageCoordinateSpace]
            Poses to draw; coordinates are scaled from the space's size to the image's size.
        channel_order : ChannelOrder | None, optional
            Channel order of an array image; required for arrays and not accepted for PIL images.
        boxes : Boxes2D[FloatArray] | None, optional
            Person boxes in the poses' space, shape (N, 4); None uses ``poses.boxes``. Boxes set each person's reference
            length and are drawn when the style says so; empty and unknown ones are replaced by the box of the drawn
            keypoints.
        labels : Sequence[str] | None, optional
            Text above each person, overriding the style's ``person_label``; empty strings draw nothing.

        Returns
        -------
        PIL.Image.Image | UInt8Array
            New image of the input's kind with the poses drawn.

        Raises
        ------
        ValueError
            If ``channel_order`` is missing for an array or given for a PIL image, or ``boxes`` or ``labels`` do not
            hold one entry per person.
        """
        if isinstance(image, Image.Image):
            if channel_order is not None:
                raise ValueError("channel_order applies to array images only; PIL images are RGB.")
            pil_canvas: Canvas[Image.Image] = Canvas.open(image, drawer=self._drawer)
            return self.draw_on(pil_canvas, poses, boxes=boxes, labels=labels).render()
        if channel_order is None:
            raise ValueError("channel_order is required for array images.")
        array_canvas: Canvas[UInt8Array] = Canvas.open(image, channel_order=channel_order, drawer=self._drawer)
        return self.draw_on(array_canvas, poses, boxes=boxes, labels=labels).render()

    def draw_on[ImageT](
        self,
        canvas: Canvas[ImageT],
        poses: PoseResult[ImageCoordinateSpace],
        *,
        boxes: Boxes2D[FloatArray] | None = None,
        labels: Sequence[str] | None = None,
    ) -> Canvas[ImageT]:
        """
        Draw poses on an open canvas, to combine them with other drawings.

        Parameters
        ----------
        canvas : Canvas[ImageT]
            Canvas to draw on; its own drawer is used.
        poses : PoseResult[ImageCoordinateSpace]
            Poses to draw; coordinates are scaled from the space's size to the canvas size.
        boxes : Boxes2D[FloatArray] | None, optional
            Person boxes in the poses' space, as for :meth:`draw`.
        labels : Sequence[str] | None, optional
            Text above each person, as for :meth:`draw`.

        Returns
        -------
        Canvas[ImageT]
            ``canvas``.

        Raises
        ------
        ValueError
            If ``boxes`` or ``labels`` do not hold one entry per person.
        """
        count: int = len(poses)
        if boxes is not None and boxes.value.shape != (count, 4):
            raise ValueError(f"boxes must have shape ({count}, 4). got {boxes.value.shape}")
        if labels is not None and len(labels) != count:
            raise ValueError(f"labels must hold one text per person ({count}). got {len(labels)}")
        if count == 0:
            return canvas
        geometry: PersonGeometry = PersonGeometry.measure(poses, canvas.width, canvas.height, self.style, boxes)
        instance_keys: IntegerArray = np.arange(count) if poses.track_ids is None else poses.track_ids
        self._draw_skeletons(
            canvas, Skeleton.prepare(poses.layout, self.style), geometry, instance_keys, poses.normalized_scores
        )
        is_framed: BoolArray = np.isfinite(geometry.boxes).all(axis=1)
        plate_colors: UInt8Array = self._person_colors(instance_keys)
        if self.style.is_box_drawn:
            self._draw_boxes(canvas, geometry.boxes[is_framed], geometry.references[is_framed], plate_colors[is_framed])
        texts: list[str] = list(labels) if labels is not None else self._label_texts(poses)
        if any(texts):
            priorities: FloatArray = (
                np.zeros(count) if poses.person_scores is None else np.nan_to_num(poses.person_scores, nan=0.0)
            )
            self._draw_labels(canvas, texts, geometry.boxes, geometry.references, plate_colors, priorities)
        return canvas

    def _draw_skeletons[ImageT](
        self,
        canvas: Canvas[ImageT],
        skeleton: Skeleton,
        geometry: PersonGeometry,
        instance_keys: IntegerArray,
        scores: FloatArray,
    ) -> None:
        style: PoseStyle = self.style
        starts_index: IntegerArray = skeleton.edge_indices[:, 0]
        ends_index: IntegerArray = skeleton.edge_indices[:, 1]
        edge_opacities: FloatArray = np.minimum(geometry.opacities[:, starts_index], geometry.opacities[:, ends_index])
        edge_references: FloatArray = geometry.references[:, np.newaxis] * skeleton.edge_scales
        joint_references: FloatArray = geometry.references[:, np.newaxis] * skeleton.keypoint_scales
        widths: Int64Array = np.maximum(np.rint(style.line_width.pixels(edge_references)), 1).astype(np.int64)
        edge_outlines: Int64Array = np.rint(style.outline_width.pixels(edge_references)).astype(np.int64)
        radii: FloatArray = style.joint_radius.pixels(joint_references)
        joint_outlines: FloatArray = style.outline_width.pixels(joint_references)
        joint_depths: FloatArray | None = geometry.relative_depths
        edge_depths: FloatArray | None = (
            None if joint_depths is None else (joint_depths[:, starts_index] + joint_depths[:, ends_index]) / 2.0
        )
        starts: FloatArray = geometry.coordinates[:, starts_index]
        ends: FloatArray = geometry.coordinates[:, ends_index]
        edge_colors: UInt8Array = skeleton.edge_colors(instance_keys)
        joint_colors: UInt8Array = (
            style.confidence_palette.colors_of(scores)
            if style.is_joint_colored_by_confidence
            else skeleton.keypoint_colors(instance_keys)
        )
        # Each opacity level is one translucent layer, from the faintest up, so confident parts end on top and the
        # outline under a faded edge fades with it instead of showing through.
        levels: FloatArray = np.unique(geometry.opacities[geometry.opacities > 0.0])
        for level in levels.tolist():
            drawn_edges: tuple[IndexArray, IndexArray] = self._back_to_front(edge_opacities == level, edge_depths)
            drawn_joints: tuple[IndexArray, IndexArray] = self._back_to_front(
                (geometry.opacities == level) & (not style.is_joint_colored_by_confidence), joint_depths
            )
            edges: tuple[FloatArray, FloatArray, Int64Array, Int64Array, UInt8Array] = (
                starts[drawn_edges],
                ends[drawn_edges],
                widths[drawn_edges],
                edge_outlines[drawn_edges],
                edge_colors[drawn_edges],
            )
            joints: tuple[FloatArray, FloatArray, FloatArray, UInt8Array] = (
                geometry.coordinates[drawn_joints],
                radii[drawn_joints],
                joint_outlines[drawn_joints],
                joint_colors[drawn_joints],
            )
            if level >= 1.0:
                self._draw_edges(canvas, *edges)
                self._draw_joints(canvas, *joints)
            else:
                with canvas.layer(level) as layer:
                    self._draw_edges(layer, *edges)
                    self._draw_joints(layer, *joints)
        if style.is_joint_colored_by_confidence:
            # Fading would mix the background into the colors that tell the scores.
            is_drawn: tuple[IndexArray, IndexArray] = self._back_to_front(geometry.opacities > 0.0, joint_depths)
            self._draw_joints(
                canvas,
                geometry.coordinates[is_drawn],
                radii[is_drawn],
                joint_outlines[is_drawn],
                joint_colors[is_drawn],
            )

    @staticmethod
    def _back_to_front(is_drawn: BoolArray, depths: FloatArray | None) -> tuple[IndexArray, IndexArray]:
        """
        Persons and columns to draw, person after person, the farthest column of each first when depths are known.
        """
        persons, columns = np.nonzero(is_drawn)
        if depths is None:
            return persons, columns
        order: IndexArray = np.lexsort((-depths[persons, columns], persons))
        return persons[order], columns[order]

    def _draw_edges[ImageT](
        self,
        canvas: Canvas[ImageT],
        starts: FloatArray,
        ends: FloatArray,
        widths: Int64Array,
        outline_widths: Int64Array,
        colors: UInt8Array,
    ) -> None:
        style: PoseStyle = self.style
        if len(starts) == 0:
            return
        if style.outline_opacity > 0.0:
            outline: LineStyle = LineStyle(color=style.outline_color, opacity=style.outline_opacity)
            canvas.draw_segments(starts, ends, outline, thicknesses=widths + 2 * outline_widths)
        canvas.draw_segments(starts, ends, colors=colors, thicknesses=widths)

    def _draw_joints[ImageT](
        self,
        canvas: Canvas[ImageT],
        centers: FloatArray,
        radii: FloatArray,
        outline_widths: FloatArray,
        colors: UInt8Array,
    ) -> None:
        style: PoseStyle = self.style
        if len(centers) == 0:
            return
        if style.outline_opacity > 0.0:
            ring: PointStyle = PointStyle(color=style.outline_color, opacity=style.outline_opacity)
            canvas.draw_points(centers, ring, radii=radii + outline_widths)
        canvas.draw_points(centers, colors=colors, radii=radii)

    def _draw_boxes[ImageT](
        self, canvas: Canvas[ImageT], boxes: FloatArray, references: FloatArray, colors: UInt8Array
    ) -> None:
        style: PoseStyle = self.style
        if len(boxes) == 0:
            return
        thicknesses: Int64Array = np.maximum(np.rint(style.box_thickness.pixels(references)), 1).astype(np.int64)
        box_style: BoxStyle = BoxStyle(
            shape=style.box_shape, corner_length=style.box_corner_length, fill_opacity=style.box_fill_opacity
        )
        canvas.draw_boxes(boxes, box_style, colors=colors, thicknesses=thicknesses)

    def _draw_labels[ImageT](
        self,
        canvas: Canvas[ImageT],
        texts: Sequence[str],
        boxes: FloatArray,
        references: FloatArray,
        plate_colors: UInt8Array,
        priorities: FloatArray,
    ) -> None:
        style: PoseStyle = self.style
        sizes: Int64Array = np.maximum(np.rint(style.label_size.pixels(references)), 1).astype(np.int64)
        is_drawn: BoolArray = np.asarray([bool(text) for text in texts], dtype=np.bool_) & np.isfinite(boxes).all(1)
        paddings: Int64Array = np.maximum(np.rint(sizes[:, np.newaxis] * np.asarray([0.4, 0.2])), 1).astype(np.int64)
        label_style: LabelStyle = LabelStyle(
            rasterizer=FreeTypeTextRasterizer(
                font_path=None if style.label_font_path is None else Path(style.label_font_path)
            ),
            text=LabelTextStyle(),
            plate=LabelPlateStyle(opacity=style.label_plate_opacity),
            box_placement=style.label_placement,
            contrast_text_color=style.readable_text_color,
        )
        canvas.draw_box_labels(
            [text for text, is_kept in zip(texts, is_drawn.tolist(), strict=True) if is_kept],
            boxes[is_drawn],
            label_style,
            plate_colors=plate_colors[is_drawn],
            priorities=priorities[is_drawn],
            text_sizes=sizes[is_drawn],
            paddings=paddings[is_drawn],
        )

    def _person_colors(self, instance_keys: IntegerArray) -> UInt8Array:
        palette: CategoricalPalette = (
            CategoricalPalette.from_colors([self.style.box_color])
            if self.style.is_box_color_fixed
            else self.style.palette
        )
        return palette.colors_of(instance_keys)

    def _label_texts(self, poses: PoseResult[ImageCoordinateSpace]) -> list[str]:
        label: PersonLabel = self.style.person_label
        track_ids: list[int] | None = None if poses.track_ids is None else poses.track_ids.tolist()
        scores: list[float] | None = None if poses.person_scores is None else poses.person_scores.tolist()
        return [
            label.text(None if track_ids is None else track_ids[index], None if scores is None else scores[index])
            for index in range(len(poses))
        ]
