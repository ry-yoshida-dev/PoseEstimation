from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import overload

import numpy as np
from array_type import BoolArray, FloatArray, Int64Array, IntegerArray, UInt8Array
from color.container import Hex
from image_drawing import (
    BoxStyle,
    Canvas,
    ChannelOrder,
    Drawer,
    DrawingBackend,
    FreeTypeTextRasterizer,
    LabelPlateStyle,
    LabelStyle,
    LineStyle,
    PointStyle,
)
from PIL import Image

from ..poses import ImageCoordinateSpace, PoseBatch
from .person_geometry import PersonGeometry
from .rgb_colors import RGBColors
from .skeleton import Skeleton
from .skeleton_items import SkeletonItems
from .styles import BoxShape, PersonLabel, PoseStyle


@dataclass(frozen=True)
class PoseVisualizer:
    """
    Draws 2D poses of any keypoint layout on images, looking the same at every resolution.

    Line widths, joint radii, outlines, boxes and labels are ratios of a reference length (by default each
    person's diagonal), so a scene rendered at 640 x 480 and at 2560 x 1920 differs only in scale. Edges and joints
    are colored by body side, person or body part, drawn over a dark outline for contrast, joints over edges, and
    faded by keypoint score; keypoints below the visibility threshold are left out with their edges. Hands and face
    of whole-body layouts are drawn finer. Everything comes from the layout's data, so every layout works.

    Poses are mapped from their space's image size onto the image drawn on, so poses estimated on a resized input
    can be drawn on the original frame.

    Attributes
    ----------
    style : PoseStyle
        Appearance of the poses.
    backend : DrawingBackend | Drawer
        Rasterizing backend by name, or a configured drawer; Pillow's supersampling anti-aliases by default.
    """

    style: PoseStyle = PoseStyle()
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
        poses: PoseBatch[ImageCoordinateSpace],
        *,
        channel_order: None = None,
        boxes: FloatArray | None = None,
        labels: Sequence[str] | None = None,
    ) -> Image.Image: ...

    @overload
    def draw(
        self,
        image: UInt8Array,
        poses: PoseBatch[ImageCoordinateSpace],
        *,
        channel_order: ChannelOrder,
        boxes: FloatArray | None = None,
        labels: Sequence[str] | None = None,
    ) -> UInt8Array: ...

    def draw(
        self,
        image: Image.Image | UInt8Array,
        poses: PoseBatch[ImageCoordinateSpace],
        *,
        channel_order: ChannelOrder | None = None,
        boxes: FloatArray | None = None,
        labels: Sequence[str] | None = None,
    ) -> Image.Image | UInt8Array:
        """
        Draw poses on a copy of an image.

        Parameters
        ----------
        image : PIL.Image.Image | UInt8Array
            PIL image in mode ``RGB``, or ``uint8`` array of shape (H, W, 3); it is not modified.
        poses : PoseBatch[ImageCoordinateSpace]
            Poses to draw; coordinates are scaled from the space's size to the image's size.
        channel_order : ChannelOrder | None, optional
            Channel order of an array image; required for arrays and not accepted for PIL images.
        boxes : FloatArray | None, optional
            Person boxes in the poses' space as (x1, y1, x2, y2), shape (N, 4), NaN rows where unknown; None uses
            ``poses.boxes``. Boxes set each person's reference length and are drawn when the style says so.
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
        poses: PoseBatch[ImageCoordinateSpace],
        *,
        boxes: FloatArray | None = None,
        labels: Sequence[str] | None = None,
    ) -> Canvas[ImageT]:
        """
        Draw poses on an open canvas, to combine them with other drawings.

        Parameters
        ----------
        canvas : Canvas[ImageT]
            Canvas to draw on; its own drawer is used.
        poses : PoseBatch[ImageCoordinateSpace]
            Poses to draw; coordinates are scaled from the space's size to the canvas size.
        boxes : FloatArray | None, optional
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
        if boxes is not None and boxes.shape != (count, 4):
            raise ValueError(f"boxes must have shape ({count}, 4). got {boxes.shape}")
        if labels is not None and len(labels) != count:
            raise ValueError(f"labels must hold one text per person ({count}). got {len(labels)}")
        if count == 0:
            return canvas
        geometry: PersonGeometry = PersonGeometry.measure(poses, canvas.width, canvas.height, self.style, boxes)
        instance_keys: IntegerArray = np.arange(count) if poses.track_ids is None else poses.track_ids
        self._draw_skeletons(canvas, Skeleton.prepare(poses.layout, self.style), geometry, instance_keys)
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
        self, canvas: Canvas[ImageT], skeleton: Skeleton, geometry: PersonGeometry, instance_keys: IntegerArray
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
        starts: FloatArray = geometry.coordinates[:, starts_index]
        ends: FloatArray = geometry.coordinates[:, ends_index]
        edge_colors: UInt8Array = skeleton.edge_colors(instance_keys)
        joint_colors: UInt8Array = skeleton.keypoint_colors(instance_keys)
        # Each opacity level is one translucent layer, from the faintest up, so confident parts end on top and the
        # outline under a faded edge fades with it instead of showing through.
        levels: FloatArray = np.unique(geometry.opacities[geometry.opacities > 0.0])
        for level in levels.tolist():
            is_edge: BoolArray = edge_opacities == level
            is_joint: BoolArray = geometry.opacities == level
            items: SkeletonItems = SkeletonItems(
                starts=starts[is_edge],
                ends=ends[is_edge],
                widths=widths[is_edge],
                outline_widths=widths[is_edge] + 2 * edge_outlines[is_edge],
                edge_colors=edge_colors[is_edge],
                centers=geometry.coordinates[is_joint],
                radii=radii[is_joint],
                outline_radii=radii[is_joint] + joint_outlines[is_joint],
                joint_colors=joint_colors[is_joint],
            )
            if level >= 1.0:
                self._draw_items(canvas, items)
            else:
                with canvas.layer(level) as layer:
                    self._draw_items(layer, items)

    def _draw_items[ImageT](self, canvas: Canvas[ImageT], items: SkeletonItems) -> None:
        style: PoseStyle = self.style
        has_edges: bool = len(items.starts) > 0
        has_joints: bool = len(items.centers) > 0
        outline_color: Hex | None = (
            None if style.outline_color is None else Hex.from_rgb_int(style.outline_color.to_rgb_int)
        )
        if outline_color is not None and has_edges:
            outline: LineStyle = LineStyle(color=outline_color, opacity=style.outline_opacity)
            canvas.draw_segments(items.starts, items.ends, outline, thicknesses=items.outline_widths)
        if has_edges:
            canvas.draw_segments(items.starts, items.ends, colors=items.edge_colors, thicknesses=items.widths)
        if outline_color is not None and has_joints:
            ring: PointStyle = PointStyle(color=outline_color, opacity=style.outline_opacity)
            canvas.draw_points(items.centers, ring, radii=items.outline_radii)
        if has_joints:
            canvas.draw_points(items.centers, colors=items.joint_colors, radii=items.radii)

    def _draw_boxes[ImageT](
        self, canvas: Canvas[ImageT], boxes: FloatArray, references: FloatArray, colors: UInt8Array
    ) -> None:
        style: PoseStyle = self.style
        if len(boxes) == 0:
            return
        thicknesses: Int64Array = np.maximum(np.rint(style.box_thickness.pixels(references)), 1).astype(np.int64)
        if style.box_fill_opacity > 0.0:
            canvas.draw_boxes(boxes, BoxStyle(thickness=0, fill_opacity=style.box_fill_opacity), colors=colors)
        match style.box_shape:
            case BoxShape.RECTANGLE:
                for thickness in np.unique(thicknesses).tolist():
                    is_selected: BoolArray = thicknesses == thickness
                    canvas.draw_boxes(boxes[is_selected], BoxStyle(thickness=thickness), colors=colors[is_selected])
            case BoxShape.CORNERS:
                canvas.draw_polylines(
                    list(self._corner_brackets(boxes, style.box_corner_length)),
                    colors=np.repeat(colors, 4, axis=0),
                    thicknesses=np.repeat(thicknesses, 4),
                )

    @staticmethod
    def _corner_brackets(boxes: FloatArray, length_ratio: float) -> FloatArray:
        """
        Three-vertex polylines tracing each box's four corners, shape (4 * N, 3, 2).
        """
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        length: FloatArray = np.minimum(x2 - x1, y2 - y1) * length_ratio
        corners: list[FloatArray] = [
            np.stack(
                [
                    np.stack([x, y + dy * length], axis=1),
                    np.stack([x, y], axis=1),
                    np.stack([x + dx * length, y], axis=1),
                ],
                axis=1,
            )
            for x, y, dx, dy in ((x1, y1, 1.0, 1.0), (x2, y1, -1.0, 1.0), (x2, y2, -1.0, -1.0), (x1, y2, 1.0, -1.0))
        ]
        return np.stack(corners, axis=1).reshape(-1, 3, 2)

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
        text_colors: UInt8Array | None = (
            None
            if style.label_text_color is None
            else np.repeat(RGBColors.of([style.label_text_color]), len(texts), axis=0)
        )
        is_drawn: BoolArray = np.asarray([bool(text) for text in texts], dtype=np.bool_) & np.isfinite(boxes).all(1)
        # Canvas.draw_box_labels takes one text size per call and treats labels drawn earlier as obstacles, so the
        # size groups are drawn in the order of their highest priority: the most important label of the image is
        # placed first. Within a group labels follow their priorities; across groups a lower-priority label of an
        # earlier group can still take a position before a higher-priority label of a later one, which needs mixed
        # sizes in one draw_box_labels call to remove.
        group_sizes: list[int] = np.unique(sizes[is_drawn]).tolist()
        group_sizes.sort(key=lambda size: -float(priorities[is_drawn & (sizes == size)].max()))
        for size in group_sizes:
            is_selected: BoolArray = is_drawn & (sizes == size)
            label_style: LabelStyle = LabelStyle(
                rasterizer=self._rasterizer(size, style.label_font_path),
                plate=LabelPlateStyle(
                    opacity=style.label_plate_opacity,
                    horizontal_padding=max(round(size * 0.4), 1),
                    vertical_padding=max(round(size * 0.2), 1),
                ),
                box_placement=style.label_placement,
                contrast_text_color=style.readable_text_color,
            )
            canvas.draw_box_labels(
                [text for text, is_kept in zip(texts, is_selected.tolist(), strict=True) if is_kept],
                boxes[is_selected],
                label_style,
                plate_colors=plate_colors[is_selected],
                text_colors=None if text_colors is None else text_colors[is_selected],
                priorities=priorities[is_selected],
            )

    @staticmethod
    @cache
    def _rasterizer(size: int, font_path: Path | None) -> FreeTypeTextRasterizer:
        return FreeTypeTextRasterizer(size=size, font_path=font_path)

    def _person_colors(self, instance_keys: IntegerArray) -> UInt8Array:
        if self.style.box_color is not None:
            return np.repeat(RGBColors.of([self.style.box_color]), len(instance_keys), axis=0)
        return self.style.palette.colors_of(instance_keys)

    def _label_texts(self, poses: PoseBatch[ImageCoordinateSpace]) -> list[str]:
        label: PersonLabel = self.style.person_label
        track_ids: list[int] | None = None if poses.track_ids is None else poses.track_ids.tolist()
        scores: list[float] | None = None if poses.person_scores is None else poses.person_scores.tolist()
        return [
            label.text(None if track_ids is None else track_ids[index], None if scores is None else scores[index])
            for index in range(len(poses))
        ]
