from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Generic, Self, TypeVar

import numpy as np
from array_type import BoolArray, FloatArray, IndexArray, IntegerArray
from array_utility import create_read_only_view
from geometry.planar import Boxes2D

from ..coordinates import CoordinateSpace
from ..keypoints import KeypointLayout, KeypointSelector
from .selected_keypoints import SelectedKeypoints

# Declared covariant: poses never take a space in, so PoseResult[ImageCoordinateSpace] is a
# PoseResult[CoordinateSpace[Points2D]], which lets ``points`` infer its return type from the space. PEP 695 syntax
# cannot state variance, and inference makes it invariant because of the dataclass's synthesized ``__replace__``.
SpaceT = TypeVar("SpaceT", bound=CoordinateSpace[object], covariant=True)


@dataclass(frozen=True, eq=False, kw_only=True)
class Poses(ABC, Generic[SpaceT]):  # noqa: UP046
    """
    Poses of several persons as NumPy arrays, one row per person: what ``PoseBatch`` and ``PoseResult`` share.

    ``select`` keeps or reorders persons by their rows, so whatever else is known about each person, such as a
    detection or an embedding, is held next to the poses in an array with the same rows and follows by plain indexing::

        rows = np.flatnonzero(poses.person_scores >= 0.5)
        poses, embeddings = poses.select(rows), embeddings[rows]

    Coordinates of keypoints that are not valid carry no meaning (estimators and conversions set them to NaN), so
    always combine them with ``is_valid``. Arrays are stored as read-only views: hand over arrays you no longer write
    to, or copies.

    Type Parameters
    ---------------
    SpaceT
        The coordinate space, which fixes the dimension: ``ImageCoordinateSpace`` for 2D, ``SpatialCoordinateSpace``
        for 3D.

    Attributes
    ----------
    layout : KeypointLayout
        Keypoint layout of every pose.
    coordinates : FloatArray
        Shape (N, K, D).
    scores : FloatArray
        Per-keypoint confidence as the model gave it, shape (N, K); for ground truth, 1 where valid. Some models
        exceed 1; ``normalized_scores`` do not.
    is_valid : BoolArray
        Whether each keypoint's location is known (predicted or labeled), shape (N, K).
    person_scores : FloatArray | None
        Per-person confidence, shape (N,), NaN where unknown.
    boxes : Boxes2D[FloatArray] | None
        Person boxes in pixels, shape (N, 4), as they were given or detected, in any format, also empty ones; NaN
        where unknown. Image spaces only.
    track_ids : IntegerArray | None
        Identity of each person across images, shape (N,), unique within an image.
    relative_depths : FloatArray | None
        Distance by which each keypoint lies behind the midpoint of the person's hips, seen from the camera, in meters,
        shape (N, K), NaN where not valid; None when the model estimates none. Image spaces only: a 3D space
        has depths in its coordinates.

    Raises
    ------
    TypeError
        If an array has the wrong dtype family.
    ValueError
        If shapes disagree with the layout or space, valid keypoints are not finite, or track ids repeat in an image.
    """

    layout: KeypointLayout
    coordinates: FloatArray
    scores: FloatArray
    is_valid: BoolArray
    person_scores: FloatArray | None = None
    boxes: Boxes2D[FloatArray] | None = None
    track_ids: IntegerArray | None = None
    relative_depths: FloatArray | None = None

    def __post_init__(self) -> None:
        self._validate_keypoint_arrays()
        self._validate_person_arrays()
        for space in self._distinct_spaces():
            if space.dimension != self.dimension:
                raise ValueError(f"Coordinates in {space!r} need {space.dimension} values, got {self.dimension}.")
            space.validate_layout(self.layout)
            if self.boxes is not None:
                space.validate_boxes(self.boxes)
        for name in ("coordinates", "scores", "is_valid", "person_scores", "track_ids", "relative_depths"):
            values: np.ndarray | None = getattr(self, name)
            if values is not None:
                object.__setattr__(self, name, create_read_only_view(values))
        if self.boxes is not None:
            boxes: Boxes2D[FloatArray] = Boxes2D(create_read_only_view(self.boxes.value), self.boxes.box_format)
            object.__setattr__(self, "boxes", boxes)

    @property
    @abstractmethod
    def image_indices(self) -> IndexArray:
        """
        Position of each person's image in the batch.

        Returns
        -------
        IndexArray
            Non-decreasing image indices, shape (N,); zeros for the poses of one image.
        """

    @property
    def normalized_scores(self) -> FloatArray:
        """
        Per-keypoint confidence limited to ``[0, 1]``, for thresholds and display.

        Scores within the range stay as they are, and those outside it, such as RTMPose peaks slightly above 1, take
        the nearest bound. Models are not rescaled: nearly every score of ``rtmw-x-l-cocktail14-384x288``, which are
        about ten times higher, becomes 1.

        Returns
        -------
        FloatArray
            Read-only scores, shape (N, K); NaN stays NaN.
        """
        return create_read_only_view(np.clip(self.scores, 0.0, 1.0))

    @property
    def person_count(self) -> int:
        """
        Number of poses, of all images together.

        Returns
        -------
        int
            N.
        """
        return int(self.coordinates.shape[0])

    @property
    def has_relative_depths(self) -> bool:
        """
        Whether the poses come with relative depths, also when there is no person.

        Returns
        -------
        bool
            True if ``relative_depths`` is not None. Always False in 3D spaces, whose coordinates hold the depths.
        """
        return self.relative_depths is not None

    @property
    def dimension(self) -> int:
        """
        Number of coordinates per keypoint.

        Returns
        -------
        int
            D.
        """
        return int(self.coordinates.shape[2])

    @abstractmethod
    def select(self, rows: IntegerArray | BoolArray) -> Self:
        """
        Keep some persons; every image stays, possibly without persons.

        Row ``i`` of the result is row ``rows[i]`` of these poses, so any array with one row per person follows as
        ``array[rows]``.

        Parameters
        ----------
        rows : IntegerArray | BoolArray
            Rows to keep, or a mask of shape (N,). Within an image they may be in any order.

        Returns
        -------
        Self
            The selected poses.

        Raises
        ------
        ValueError
            If the rows of an image do not follow those of the images before it; ``row_groups.select`` of a batch
            orders any rows by image.
        IndexError
            If a row does not exist or a mask has another length. Negative rows do not exist: ``-1`` often marks
            something without a match, and would take the last person.
        """

    def select_keypoints(self, selector: KeypointSelector) -> SelectedKeypoints:
        """
        Arrays of the selected keypoints, such as a body part, for every person.

        Parameters
        ----------
        selector : KeypointSelector
            A body part, one keypoint, or keypoints in the order to return them.

        Returns
        -------
        SelectedKeypoints
            Read-only sub-arrays.
        """
        indices: IndexArray = self.layout.indices_of(selector)
        return SelectedKeypoints(
            keypoints=self.layout.keypoints_at(indices),
            indices=indices,
            coordinates=create_read_only_view(self.coordinates[:, indices]),
            scores=create_read_only_view(self.scores[:, indices]),
            is_valid=create_read_only_view(self.is_valid[:, indices]),
            relative_depths=None
            if self.relative_depths is None
            else create_read_only_view(self.relative_depths[:, indices]),
        )

    def keypoint_bounds(self) -> tuple[FloatArray, FloatArray]:
        """
        Per-person minimum and maximum coordinates over the valid keypoints.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Minimum and maximum, each of shape (N, D); NaN for persons without valid keypoints. In an image space
            they are the corners of the tight keypoint box.
        """
        is_valid: BoolArray = self.is_valid[:, :, np.newaxis]
        minimum: FloatArray = np.where(is_valid, self.coordinates, np.inf).min(axis=1, initial=np.inf)
        maximum: FloatArray = np.where(is_valid, self.coordinates, -np.inf).max(axis=1, initial=-np.inf)
        is_any_valid: BoolArray = self.is_valid.any(axis=1)[:, np.newaxis]
        return np.where(is_any_valid, minimum, np.nan), np.where(is_any_valid, maximum, np.nan)

    @staticmethod
    def _check_rows(rows: IntegerArray | BoolArray) -> None:
        # Untyped callers pass lists, which index the arrays as well.
        if np.any(np.less(rows, 0)):
            raise IndexError(f"rows must not be negative. got {int(np.min(rows))}")

    @abstractmethod
    def _distinct_spaces(self) -> Iterable[SpaceT]:
        """
        Every space the coordinates are in, for validating each once.
        """

    def _validate_keypoint_arrays(self) -> None:
        coordinates: FloatArray = self.coordinates
        keypoints: int = self.layout.size
        if not np.issubdtype(coordinates.dtype, np.floating):
            raise TypeError(f"Coordinates must be floating point, got {coordinates.dtype}.")
        if coordinates.ndim != 3 or coordinates.shape[1] != keypoints:
            raise ValueError(f"Coordinates must have shape (N, {keypoints}, D), got {coordinates.shape}.")
        if not np.issubdtype(self.scores.dtype, np.floating):
            raise TypeError(f"Scores must be floating point, got {self.scores.dtype}.")
        for name, values in (("scores", self.scores), ("is_valid", self.is_valid)):
            if values.shape != coordinates.shape[:2]:
                raise ValueError(f"{name} must have shape {coordinates.shape[:2]}, got {values.shape}.")
        if self.is_valid.dtype != np.bool_:
            raise TypeError(f"is_valid must be boolean, got {self.is_valid.dtype}.")
        if not np.all(np.isfinite(coordinates[self.is_valid])):
            raise ValueError("Valid keypoints must have finite coordinates.")
        if not np.all(np.isfinite(self.scores[self.is_valid])):
            raise ValueError("Valid keypoints must have finite scores.")
        depths: FloatArray | None = self.relative_depths
        if depths is None:
            return
        if self.dimension != 2:
            raise ValueError("Relative depths belong to 2D coordinates; 3D ones hold their depth.")
        if not np.issubdtype(depths.dtype, np.floating):
            raise TypeError(f"Relative depths must be floating point, got {depths.dtype}.")
        if depths.shape != coordinates.shape[:2]:
            raise ValueError(f"Relative depths must have shape {coordinates.shape[:2]}, got {depths.shape}.")
        if not np.all(np.isfinite(depths[self.is_valid])):
            raise ValueError("Valid keypoints must have finite relative depths.")

    def _validate_person_arrays(self) -> None:
        count: int = self.person_count
        if self.person_scores is not None:
            if not np.issubdtype(self.person_scores.dtype, np.floating):
                raise TypeError(f"Person scores must be floating point, got {self.person_scores.dtype}.")
            if self.person_scores.shape != (count,):
                raise ValueError(f"Person scores must have shape ({count},), got {self.person_scores.shape}.")
            if np.any(np.isinf(self.person_scores)):
                raise ValueError("Person scores must be finite, or NaN where unknown.")
        if self.boxes is not None:
            if not np.issubdtype(self.boxes.value.dtype, np.floating):
                raise TypeError(f"Boxes must be floating point, got {self.boxes.value.dtype}.")
            if self.boxes.value.shape != (count, 4):
                raise ValueError(f"Boxes must have shape ({count}, 4), got {self.boxes.value.shape}.")
        if self.track_ids is not None:
            if not np.issubdtype(self.track_ids.dtype, np.integer):
                raise TypeError(f"Track ids must be integers, got {self.track_ids.dtype}.")
            if self.track_ids.shape != (count,):
                raise ValueError(f"Track ids must have shape ({count},), got {self.track_ids.shape}.")
            order: IndexArray = np.lexsort((self.track_ids, self.image_indices))
            is_same_track: BoolArray = np.diff(self.track_ids[order]) == 0
            is_same_image: BoolArray = np.diff(self.image_indices[order]) == 0
            if np.any(is_same_track & is_same_image):
                raise ValueError("Track ids must be unique within an image.")
