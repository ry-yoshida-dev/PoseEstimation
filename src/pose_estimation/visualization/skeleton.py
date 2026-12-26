from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray, IndexArray, IntegerArray, UInt8Array
from color import CategoricalPalette

from ..keypoints import BodyPart, KeypointLayout, Side
from .styles import ColorMode, PoseStyle

_BODY_PARTS: tuple[BodyPart, ...] = tuple(BodyPart)
_SIDES: tuple[Side, ...] = (Side.LEFT, Side.RIGHT, Side.CENTER)


@dataclass(frozen=True)
class Skeleton:
    """
    Colors and relative line widths the visualizer draws the edges and joints of a layout with.

    Everything is derived from the layout's data (edges, keypoint sides and body parts), so every layout is drawn
    the same way without per-layout code.

    Attributes
    ----------
    edge_indices : IndexArray
        Start and end keypoint of every edge, shape (E, 2).
    keypoint_scales : FloatArray
        Size factor of every keypoint from the style's part scales, shape (K,).
    edge_scales : FloatArray
        Size factor of every edge, the smaller one of its keypoints, shape (E,).
    color_table : UInt8Array
        RGB colors the keys index, shape (C, 3).
    keypoint_color_keys : IndexArray
        Row of ``color_table`` for every keypoint, shape (K,); unused when colored by instance.
    edge_color_keys : IndexArray
        Row of ``color_table`` for every edge, shape (E,); unused when colored by instance.
    is_colored_by_instance : bool
        Whether colors follow the person instead of the keys.
    """

    edge_indices: IndexArray
    keypoint_scales: FloatArray
    edge_scales: FloatArray
    color_table: UInt8Array
    keypoint_color_keys: IndexArray
    edge_color_keys: IndexArray
    is_colored_by_instance: bool

    @staticmethod
    def prepare(layout: KeypointLayout, style: PoseStyle) -> Skeleton:
        """
        Derive the drawing data of a layout.

        Parameters
        ----------
        layout : KeypointLayout
            Layout of the poses.
        style : PoseStyle
            Style to draw them in.

        Returns
        -------
        Skeleton
            The prepared skeleton.
        """
        edge_indices: IndexArray = layout.edge_indices
        keypoint_scales: FloatArray = Skeleton._keypoint_scales(layout, style)
        edge_scales: FloatArray = np.minimum(keypoint_scales[edge_indices[:, 0]], keypoint_scales[edge_indices[:, 1]])
        palette: UInt8Array = style.palette.rgb
        sides: UInt8Array = CategoricalPalette.from_colors([style.side_palette.color_of(side) for side in _SIDES]).rgb
        keypoint_keys: IndexArray
        edge_keys: IndexArray
        table: UInt8Array
        match style.color_mode:
            case ColorMode.BY_SIDE:
                table = sides
                keypoint_keys = np.asarray([_SIDES.index(side) for side in layout.sides], dtype=np.intp)
                edge_keys = np.asarray(
                    [_SIDES.index(side) for side in layout.edge_sides(style.edge_side_policy)], dtype=np.intp
                )
            case ColorMode.BY_BODY_PART:
                # Keypoints and edges outside every body part take the midline color, appended after the palette.
                table = np.concatenate([palette, sides[_SIDES.index(Side.CENTER)][np.newaxis]])
                membership: BoolArray = Skeleton._membership(layout)
                keypoint_parts: IntegerArray = Skeleton._most_specific_parts(layout, membership)
                edge_parts: IntegerArray = Skeleton._most_specific_parts(
                    layout, membership[:, edge_indices[:, 0]] & membership[:, edge_indices[:, 1]]
                )
                keypoint_keys = np.where(keypoint_parts >= 0, keypoint_parts % len(palette), len(palette))
                edge_keys = np.where(edge_parts >= 0, edge_parts % len(palette), len(palette))
            case ColorMode.BY_INSTANCE:
                table = palette
                keypoint_keys = np.zeros(layout.size, dtype=np.intp)
                edge_keys = np.zeros(len(edge_indices), dtype=np.intp)
        return Skeleton(
            edge_indices=edge_indices,
            keypoint_scales=keypoint_scales,
            edge_scales=edge_scales,
            color_table=table,
            keypoint_color_keys=keypoint_keys.astype(np.intp),
            edge_color_keys=edge_keys.astype(np.intp),
            is_colored_by_instance=style.color_mode is ColorMode.BY_INSTANCE,
        )

    def keypoint_colors(self, instance_keys: IntegerArray) -> UInt8Array:
        """
        Look up the color of every joint of every person.

        Parameters
        ----------
        instance_keys : IntegerArray
            Identity of each person for coloring by instance, such as track ids, shape (N,).

        Returns
        -------
        UInt8Array
            RGB colors, shape (N, K, 3).
        """
        return self._colors(self.keypoint_color_keys, instance_keys)

    def edge_colors(self, instance_keys: IntegerArray) -> UInt8Array:
        """
        Look up the color of every edge of every person.

        Parameters
        ----------
        instance_keys : IntegerArray
            Identity of each person for coloring by instance, such as track ids, shape (N,).

        Returns
        -------
        UInt8Array
            RGB colors, shape (N, E, 3).
        """
        return self._colors(self.edge_color_keys, instance_keys)

    def _colors(self, keys: IndexArray, instance_keys: IntegerArray) -> UInt8Array:
        if self.is_colored_by_instance:
            rows: IntegerArray = np.mod(instance_keys, len(self.color_table))
            return np.repeat(self.color_table[rows][:, np.newaxis], len(keys), axis=1)
        return np.repeat(self.color_table[keys][np.newaxis], len(instance_keys), axis=0)

    @staticmethod
    def _keypoint_scales(layout: KeypointLayout, style: PoseStyle) -> FloatArray:
        # Results narrowed to body parts are drawn as fine as in the whole skeleton they were taken from.
        full: KeypointLayout = layout.full
        scales: FloatArray = np.ones(full.size, dtype=np.float64)
        for part_scale in style.part_scales:
            if not full.supports(part_scale.part):
                continue
            indices: IndexArray = full.indices_of(part_scale.part)
            # A part spanning the whole layout is the subject itself, already sized by the reference length.
            if len(indices) < full.size:
                scales[indices] = np.minimum(scales[indices], part_scale.scale)
        return scales if layout.restriction is None else scales[layout.restriction.indices]

    @staticmethod
    def _membership(layout: KeypointLayout) -> BoolArray:
        membership: BoolArray = np.zeros((len(layout.parts), layout.size), dtype=np.bool_)
        for row, part in enumerate(layout.parts):
            membership[row, layout.indices_of(part)] = True
        return membership

    @staticmethod
    def _most_specific_parts(layout: KeypointLayout, is_member: BoolArray) -> IntegerArray:
        """
        Position in ``BodyPart`` of the smallest part containing each column, or -1 where none does.
        """
        if len(layout.parts) == 0:
            return np.full(is_member.shape[1], -1, dtype=np.intp)
        sizes: IntegerArray = np.asarray([len(layout.indices_of(part)) for part in layout.parts], dtype=np.intp)
        ranked: IntegerArray = np.where(is_member, sizes[:, np.newaxis], layout.size + 1)
        smallest: IndexArray = np.argmin(ranked, axis=0)
        positions: IndexArray = np.asarray([_BODY_PARTS.index(part) for part in layout.parts], dtype=np.intp)
        return np.where(is_member.any(axis=0), positions[smallest], -1)
