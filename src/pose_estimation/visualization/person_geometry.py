from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray

from ..poses import ImageCoordinateSpace, PoseBatch
from .pixel_mapping import PixelMapping
from .styles import PoseStyle


@dataclass(frozen=True)
class PersonGeometry:
    """
    Where and how large every person is drawn on a canvas.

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
    """

    coordinates: FloatArray
    opacities: FloatArray
    references: FloatArray
    boxes: FloatArray

    @staticmethod
    def measure(
        poses: PoseBatch[ImageCoordinateSpace],
        width: int,
        height: int,
        style: PoseStyle,
        boxes: FloatArray | None = None,
    ) -> PersonGeometry:
        """
        Map poses onto a canvas and measure every person.

        Parameters
        ----------
        poses : PoseBatch[ImageCoordinateSpace]
            Poses to draw, scaled from their space's image size to the canvas size.
        width : int
            Canvas width in pixels.
        height : int
            Canvas height in pixels.
        style : PoseStyle
            Style deciding visibility, the reference length and box padding.
        boxes : FloatArray | None
            Person boxes in the poses' space as (x1, y1, x2, y2), shape (N, 4), with NaN rows where unknown;
            None uses the poses' own boxes.

        Returns
        -------
        PersonGeometry
            The measured persons.
        """
        mapping: PixelMapping = PixelMapping.between(poses.space, width, height)
        count: int = len(poses)
        coordinates: FloatArray = mapping.points(np.where(poses.is_valid[:, :, np.newaxis], poses.coordinates, np.nan))
        opacities: FloatArray = style.confidence_opacity.opacities(poses.scores, poses.is_valid)
        source_boxes: FloatArray | None = poses.boxes if boxes is None else boxes
        given_boxes: FloatArray = np.full((count, 4), np.nan) if source_boxes is None else mapping.boxes(source_boxes)
        keypoint_boxes: FloatArray = PersonGeometry._keypoint_boxes(coordinates, opacities > 0.0)
        is_given: BoolArray = np.isfinite(given_boxes).all(axis=1)
        chosen: FloatArray = np.where(is_given[:, np.newaxis], given_boxes, keypoint_boxes)
        diagonals: FloatArray = np.hypot(chosen[:, 2] - chosen[:, 0], chosen[:, 3] - chosen[:, 1])
        references: FloatArray = np.nan_to_num(style.size_reference.lengths(diagonals, width, height), nan=0.0)
        padding: FloatArray = (references * style.box_padding)[:, np.newaxis] * np.asarray([-1.0, -1.0, 1.0, 1.0])
        drawn_boxes: FloatArray = np.where(is_given[:, np.newaxis], given_boxes, keypoint_boxes + padding)
        return PersonGeometry(coordinates=coordinates, opacities=opacities, references=references, boxes=drawn_boxes)

    @staticmethod
    def _keypoint_boxes(coordinates: FloatArray, is_drawn: BoolArray) -> FloatArray:
        mask: BoolArray = is_drawn[:, :, np.newaxis]
        minimum: FloatArray = np.where(mask, coordinates, np.inf).min(axis=1, initial=np.inf)
        maximum: FloatArray = np.where(mask, coordinates, -np.inf).max(axis=1, initial=-np.inf)
        is_any: BoolArray = is_drawn.any(axis=1)[:, np.newaxis]
        return np.where(is_any, np.concatenate([minimum, maximum], axis=1), np.nan)
