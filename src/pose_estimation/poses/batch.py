from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np
from array_type import BoolArray, FloatArray, IndexArray, IntegerArray
from geometry.planar import Box2DFormat, Boxes2D

from ..keypoints import KeypointLayout, KeypointSelector
from ..read_only_array import ReadOnlyArray
from .coordinate_space import CoordinateSpace
from .selection import PoseSelection

# Declared covariant: a batch never takes a space in, so PoseBatch[ImageCoordinateSpace] is a
# PoseBatch[CoordinateSpace[Points2D]], which lets ``points`` infer its return type from the space. PEP 695 syntax
# cannot state variance, and inference makes it invariant because of the dataclass's synthesized ``__replace__``.
SpaceT = TypeVar("SpaceT", bound=CoordinateSpace[object], covariant=True)


@dataclass(frozen=True, eq=False)
class PoseBatch(Generic[SpaceT]):  # noqa: UP046
    """
    Poses of N persons over the K keypoints of one layout, with D coordinates each.

    Usually the rows are the persons of one image; :meth:`PoseSequence.track` also returns one person over frames as
    a batch whose rows are frames. Coordinates of keypoints that are not valid carry no meaning (conversions set
    them to NaN), so always combine them with ``is_valid``. Arrays are stored as read-only views: hand over arrays
    you no longer write to, or copies.

    Build batches with :meth:`create`, which fills defaults for the optional arrays.

    Type Parameters
    ---------------
    SpaceT
        The coordinate space, which fixes the dimension: ``ImageCoordinateSpace`` for 2D, ``SpatialCoordinateSpace``
        for 3D.

    Parameters
    ----------
    layout : KeypointLayout
        Keypoint layout of every pose.
    space : SpaceT
        Space of the coordinates.
    coordinates : FloatArray
        Shape (N, K, D).
    scores : FloatArray
        Per-keypoint confidence, shape (N, K); for ground truth, 1 where valid.
    is_valid : BoolArray
        Whether each keypoint's location is known (predicted or labeled), shape (N, K).
    is_visible : BoolArray
        Whether each keypoint is visible rather than occluded, shape (N, K); a subset of ``is_valid``. COCO's
        visibility 0, 1 and 2 map to invalid, valid but not visible, and visible.
    person_scores : FloatArray | None
        Per-person confidence, shape (N,), NaN where unknown.
    boxes : FloatArray | None
        Person boxes in pixels as x1, y1, x2, y2, shape (N, 4), with all-NaN rows where unknown; image spaces only.
    track_ids : IntegerArray | None
        Identity of each person across frames, shape (N,), unique within the batch.

    Raises
    ------
    TypeError
        If an array has the wrong dtype family.
    ValueError
        If shapes disagree with the layout or space, valid keypoints are not finite, visible keypoints are not
        valid, boxes are malformed or track ids repeat.
    """

    layout: KeypointLayout
    space: SpaceT
    coordinates: FloatArray
    scores: FloatArray
    is_valid: BoolArray
    is_visible: BoolArray
    person_scores: FloatArray | None = None
    boxes: FloatArray | None = None
    track_ids: IntegerArray | None = None

    def __post_init__(self) -> None:
        self.space.validate_layout(self.layout)
        count: int = self._validate_keypoint_arrays()
        self._validate_person_arrays(count)
        for name in ("coordinates", "scores", "is_valid", "is_visible", "person_scores", "boxes", "track_ids"):
            values: np.ndarray | None = getattr(self, name)
            if values is not None:
                object.__setattr__(self, name, ReadOnlyArray.of(values))

    def _validate_keypoint_arrays(self) -> int:
        coordinates: FloatArray = self.coordinates
        expected: tuple[int, int] = (self.layout.size, self.space.dimension)
        if not np.issubdtype(coordinates.dtype, np.floating):
            raise TypeError(f"Coordinates must be floating point, got {coordinates.dtype}.")
        if coordinates.ndim != 3 or coordinates.shape[1:] != expected:
            raise ValueError(f"Coordinates must have shape (N, {expected[0]}, {expected[1]}), got {coordinates.shape}.")
        count: int = coordinates.shape[0]
        if not np.issubdtype(self.scores.dtype, np.floating):
            raise TypeError(f"Scores must be floating point, got {self.scores.dtype}.")
        for name, values in (("scores", self.scores), ("is_valid", self.is_valid), ("is_visible", self.is_visible)):
            if values.shape != (count, expected[0]):
                raise ValueError(f"{name} must have shape ({count}, {expected[0]}), got {values.shape}.")
        if self.is_valid.dtype != np.bool_ or self.is_visible.dtype != np.bool_:
            raise TypeError(f"Masks must be boolean, got {self.is_valid.dtype} and {self.is_visible.dtype}.")
        if np.any(self.is_visible & ~self.is_valid):
            raise ValueError("A keypoint marked visible must also be valid.")
        if not np.all(np.isfinite(coordinates[self.is_valid])):
            raise ValueError("Valid keypoints must have finite coordinates.")
        if not np.all(np.isfinite(self.scores[self.is_valid])):
            raise ValueError("Valid keypoints must have finite scores.")
        return count

    def _validate_person_arrays(self, count: int) -> None:
        if self.person_scores is not None:
            if not np.issubdtype(self.person_scores.dtype, np.floating):
                raise TypeError(f"Person scores must be floating point, got {self.person_scores.dtype}.")
            if self.person_scores.shape != (count,):
                raise ValueError(f"Person scores must have shape ({count},), got {self.person_scores.shape}.")
            if np.any(np.isinf(self.person_scores)):
                raise ValueError("Person scores must be finite, or NaN where unknown.")
        if self.boxes is not None:
            self._validate_boxes(self.boxes, count)
        if self.track_ids is not None:
            if not np.issubdtype(self.track_ids.dtype, np.integer):
                raise TypeError(f"Track ids must be integers, got {self.track_ids.dtype}.")
            if self.track_ids.shape != (count,):
                raise ValueError(f"Track ids must have shape ({count},), got {self.track_ids.shape}.")
            if np.unique(self.track_ids).size != count:
                raise ValueError("Track ids must be unique within a batch.")

    def _validate_boxes(self, boxes: FloatArray, count: int) -> None:
        if not np.issubdtype(boxes.dtype, np.floating):
            raise TypeError(f"Boxes must be floating point, got {boxes.dtype}.")
        if boxes.shape != (count, 4):
            raise ValueError(f"Boxes must have shape ({count}, 4), got {boxes.shape}.")
        self.space.validate_boxes(boxes)
        is_known: BoolArray = np.isfinite(boxes).all(axis=1)
        if not np.all(is_known | np.isnan(boxes).all(axis=1)):
            raise ValueError("Each box must be finite, or all NaN where unknown.")
        known: FloatArray = boxes[is_known]
        if np.any(known[:, 0] > known[:, 2]) or np.any(known[:, 1] > known[:, 3]):
            raise ValueError("Boxes must satisfy x1 <= x2 and y1 <= y2.")

    @staticmethod
    def create[CreatedSpaceT: CoordinateSpace[object]](
        layout: KeypointLayout,
        space: CreatedSpaceT,
        coordinates: FloatArray,
        scores: FloatArray | None = None,
        is_valid: BoolArray | None = None,
        is_visible: BoolArray | None = None,
        person_scores: FloatArray | None = None,
        boxes: FloatArray | Boxes2D | None = None,
        track_ids: IntegerArray | None = None,
    ) -> PoseBatch[CreatedSpaceT]:
        """
        Build a batch, filling defaults for the arrays not given.

        Parameters
        ----------
        layout : KeypointLayout
            Keypoint layout of every pose.
        space : CreatedSpaceT
            Space of the coordinates.
        coordinates : FloatArray
            Shape (N, K, D).
        scores : FloatArray | None
            Shape (N, K); by default 1 for valid keypoints and 0 otherwise.
        is_valid : BoolArray | None
            Shape (N, K); by default the keypoints whose coordinates are all finite.
        is_visible : BoolArray | None
            Shape (N, K); by default equal to ``is_valid``.
        person_scores : FloatArray | None
            Shape (N,).
        boxes : FloatArray | Boxes2D | None
            Person boxes as an (N, 4) x1, y1, x2, y2 array or as Geometry boxes of any format.
        track_ids : IntegerArray | None
            Shape (N,).

        Returns
        -------
        PoseBatch[CreatedSpaceT]
            The validated batch.

        Raises
        ------
        ValueError
            If ``coordinates`` is not three-dimensional, or the batch is invalid as described for the class.
        """
        if coordinates.ndim != 3:
            raise ValueError(f"Coordinates must have shape (N, K, D), got {coordinates.shape}.")
        resolved_is_valid: BoolArray = np.isfinite(coordinates).all(axis=-1) if is_valid is None else is_valid
        resolved_scores: FloatArray = resolved_is_valid.astype(coordinates.dtype) if scores is None else scores
        resolved_boxes: FloatArray | None = (
            np.asarray(boxes.to_format(Box2DFormat.XYXY), dtype=np.float64) if isinstance(boxes, Boxes2D) else boxes
        )
        return PoseBatch(
            layout=layout,
            space=space,
            coordinates=coordinates,
            scores=resolved_scores,
            is_valid=resolved_is_valid,
            is_visible=resolved_is_valid if is_visible is None else is_visible,
            person_scores=person_scores,
            boxes=resolved_boxes,
            track_ids=track_ids,
        )

    @staticmethod
    def empty[CreatedSpaceT: CoordinateSpace[object]](
        layout: KeypointLayout, space: CreatedSpaceT
    ) -> PoseBatch[CreatedSpaceT]:
        """
        Build a batch without persons, such as for an image where nobody was detected.

        Parameters
        ----------
        layout : KeypointLayout
            Keypoint layout.
        space : CreatedSpaceT
            Space of the coordinates.

        Returns
        -------
        PoseBatch[CreatedSpaceT]
            Batch with N = 0.
        """
        return PoseBatch.create(layout, space, np.zeros((0, layout.size, space.dimension), dtype=np.float64))

    def __len__(self) -> int:
        return int(self.coordinates.shape[0])

    def __repr__(self) -> str:
        return (
            f"PoseBatch(layout={self.layout.name!r}, space={self.space!r}, "
            + f"persons={len(self)}, coordinates={self.coordinates.dtype})"
        )

    @property
    def person_count(self) -> int:
        """
        Number of poses.

        Returns
        -------
        int
            N.
        """
        return len(self)

    @property
    def dimension(self) -> int:
        """
        Number of coordinates per keypoint.

        Returns
        -------
        int
            D.
        """
        return self.space.dimension

    def select(self, selector: KeypointSelector) -> PoseSelection:
        """
        Arrays of the selected keypoints, such as a body part, for every person.

        Parameters
        ----------
        selector : KeypointSelector
            A body part, one keypoint, or keypoints in the order to return them.

        Returns
        -------
        PoseSelection
            Read-only sub-arrays.
        """
        indices: IndexArray = self.layout.indices_of(selector)
        return PoseSelection(
            keypoints=self.layout.keypoints_at(indices),
            indices=indices,
            coordinates=ReadOnlyArray.of(self.coordinates[:, indices]),
            scores=ReadOnlyArray.of(self.scores[:, indices]),
            is_valid=ReadOnlyArray.of(self.is_valid[:, indices]),
            is_visible=ReadOnlyArray.of(self.is_visible[:, indices]),
        )

    def take(self, persons: IndexArray | BoolArray | Sequence[int]) -> PoseBatch[SpaceT]:
        """
        Batch with a subset of the persons, such as those above a score threshold.

        Parameters
        ----------
        persons : IndexArray | BoolArray | Sequence[int]
            Person indices, or a boolean mask of shape (N,).

        Returns
        -------
        PoseBatch[SpaceT]
            The selected persons in the given order.

        Raises
        ------
        ValueError
            If a mask does not have shape (N,).
        """
        selection: np.ndarray = np.asarray(persons)
        if selection.dtype == np.bool_ and selection.shape != (len(self),):
            raise ValueError(f"A person mask must have shape ({len(self)},), got {selection.shape}.")
        if selection.dtype != np.bool_:
            selection = selection.astype(np.intp, copy=False)
        return PoseBatch(
            layout=self.layout,
            space=self.space,
            coordinates=self.coordinates[selection],
            scores=self.scores[selection],
            is_valid=self.is_valid[selection],
            is_visible=self.is_visible[selection],
            person_scores=None if self.person_scores is None else self.person_scores[selection],
            boxes=None if self.boxes is None else self.boxes[selection],
            track_ids=None if self.track_ids is None else self.track_ids[selection],
        )

    def flip_horizontal(self) -> PoseBatch[SpaceT]:
        """
        Mirror every pose left-right, swapping left and right keypoints so that names stay correct.

        Coordinates are reflected by the space, then reordered with the layout's flip permutation, so the mirrored
        left wrist becomes the new right wrist. Boxes are reflected with the coordinates. Flipping twice restores
        the batch.

        Returns
        -------
        PoseBatch[SpaceT]
            The mirrored batch.
        """
        permutation: IndexArray = self.layout.flip_permutation
        return PoseBatch(
            layout=self.layout,
            space=self.space,
            coordinates=self.space.mirror(self.coordinates)[:, permutation],
            scores=self.scores[:, permutation],
            is_valid=self.is_valid[:, permutation],
            is_visible=self.is_visible[:, permutation],
            person_scores=self.person_scores,
            boxes=None if self.boxes is None else self.space.mirror_boxes(self.boxes),
            track_ids=self.track_ids,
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

    def points[PointsT](
        self: PoseBatch[CoordinateSpace[PointsT]], person_index: int, is_valid_only: bool = True
    ) -> PointsT:
        """
        One person's keypoints as Geometry points (``Points2D`` in an image space, ``Points3D`` in a 3D space).

        Parameters
        ----------
        person_index : int
            Row of the person.
        is_valid_only : bool
            Whether to keep only the valid keypoints, in index order; otherwise all K rows, invalid ones included.

        Returns
        -------
        PointsT
            The points.

        Raises
        ------
        IndexError
            If ``person_index`` is outside the batch.
        """
        if not 0 <= person_index < len(self):
            raise IndexError(f"Person {person_index} is outside a batch of {len(self)}.")
        coordinates: FloatArray = self.coordinates[person_index]
        if is_valid_only:
            coordinates = coordinates[self.is_valid[person_index]]
        return self.space.to_points(np.array(coordinates))

    def geometry_boxes(self) -> Boxes2D | None:
        """
        Person boxes as Geometry XYXY boxes.

        Returns
        -------
        Boxes2D | None
            The boxes, or None when the batch has none. Geometry requires x1 < x2 and y1 < y2, so degenerate or
            unknown boxes raise its ``ValueError``.
        """
        if self.boxes is None:
            return None
        return Boxes2D.register(np.array(self.boxes), Box2DFormat.XYXY)
