from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray
from geometry.planar import Box2DFormat, Boxes2D

from ..coordinates import ImageCoordinateSpace
from ..results import PoseResult
from .style import PoseStyle


@dataclass(frozen=True)
class PersonGeometry:
    """
    Where and how large the visualizer draws every person.

    Attributes
    ----------
    coordinates : FloatArray
        Keypoints in canvas pixels, shape (N, K, 2); NaN where not valid.
    opacities : FloatArray
        Opacity of every keypoint, shape (N, K); 0 for hidden keypoints.
    references : FloatArray
        Reference length of every person in canvas pixels, shape (N,); 0 for persons with nothing to measure.
    boxes : FloatArray
        Box of every person in canvas pixels as (x1, y1, x2, y2), shape (N, 4): the given box, or the box of the
        drawn keypoints widened by the style's padding, or NaN when neither exists.
    relative_depths : FloatArray | None
        Depth of every keypoint within its person, shape (N, K), which orders its edges; None when unknown.
    """

    coordinates: FloatArray
    opacities: FloatArray
    references: FloatArray
    boxes: FloatArray
    relative_depths: FloatArray | None

    @staticmethod
    def measure(
        poses: PoseResult[ImageCoordinateSpace],
        width: int,
        height: int,
        style: PoseStyle,
        boxes: Boxes2D[FloatArray] | None = None,
    ) -> PersonGeometry:
        """
        Map poses onto a canvas and measure every person.

        Parameters
        ----------
        poses : PoseResult[ImageCoordinateSpace]
            Poses to draw, scaled from their space's image size to the canvas size.
        width : int
            Canvas width in pixels.
        height : int
            Canvas height in pixels.
        style : PoseStyle
            Style deciding visibility, the reference length and box padding.
        boxes : Boxes2D[FloatArray] | None
            Person boxes in the poses' space, shape (N, 4); None uses the poses' own boxes. Boxes that are empty or not
            finite count as unknown.

        Returns
        -------
        PersonGeometry
            The measured persons.
        """
        count: int = len(poses)
        coordinates: FloatArray = PersonGeometry._to_canvas(
            np.where(poses.is_valid[:, :, np.newaxis], poses.coordinates, np.nan), poses.space, width, height
        )
        opacities: FloatArray = style.confidence_opacity.opacities(poses.normalized_scores, poses.is_valid)
        source_boxes: Boxes2D[FloatArray] | None = poses.boxes if boxes is None else boxes
        is_given: BoolArray = np.zeros(count, dtype=np.bool_)
        given_boxes: FloatArray = np.full((count, 4), np.nan)
        if source_boxes is not None:
            is_given = source_boxes.is_valid()
            corners: FloatArray = source_boxes.to_format(Box2DFormat.XYXY).reshape(-1, 2, 2)
            given_boxes = PersonGeometry._to_canvas(corners, poses.space, width, height).reshape(-1, 4)
        keypoint_boxes: FloatArray = PersonGeometry._keypoint_boxes(coordinates, opacities > 0.0)
        chosen: FloatArray = np.where(is_given[:, np.newaxis], given_boxes, keypoint_boxes)
        diagonals: FloatArray = np.hypot(chosen[:, 2] - chosen[:, 0], chosen[:, 3] - chosen[:, 1])
        references: FloatArray = (
            np.nan_to_num(diagonals, nan=0.0)
            if style.image_reference_share is None
            else np.full(count, np.hypot(width, height) * style.image_reference_share)
        )
        padding: FloatArray = (references * style.box_padding)[:, np.newaxis] * np.asarray([-1.0, -1.0, 1.0, 1.0])
        drawn_boxes: FloatArray = np.where(is_given[:, np.newaxis], given_boxes, keypoint_boxes + padding)
        return PersonGeometry(
            coordinates=coordinates,
            opacities=opacities,
            references=references,
            boxes=drawn_boxes,
            relative_depths=poses.relative_depths,
        )

    @staticmethod
    def _to_canvas(points: FloatArray, space: ImageCoordinateSpace, width: int, height: int) -> FloatArray:
        """
        Points of shape (..., 2) in the pixels of a canvas whose integers are pixel centers.
        """
        scale: FloatArray = np.asarray([width / space.width, height / space.height], dtype=np.float64)
        return (np.asarray(points, dtype=np.float64) + space.pixel_origin.edge_offset) * scale - 0.5

    @staticmethod
    def _keypoint_boxes(coordinates: FloatArray, is_drawn: BoolArray) -> FloatArray:
        mask: BoolArray = is_drawn[:, :, np.newaxis]
        minimum: FloatArray = np.where(mask, coordinates, np.inf).min(axis=1, initial=np.inf)
        maximum: FloatArray = np.where(mask, coordinates, -np.inf).max(axis=1, initial=-np.inf)
        is_any: BoolArray = is_drawn.any(axis=1)[:, np.newaxis]
        return np.where(is_any, np.concatenate([minimum, maximum], axis=1), np.nan)
