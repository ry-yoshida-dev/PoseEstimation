from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Self, override

import numpy as np
from array_type import BoolArray, FloatArray, IndexArray, IntegerArray
from geometry.planar import Boxes2D

from ...coordinates import CoordinateSpace
from ...keypoints import KeypointLayout
from ..base import Poses, SpaceT


@dataclass(frozen=True, eq=False, kw_only=True)
class PoseResult(Poses[SpaceT]):
    """
    Poses of the persons of one image, such as ``batch[i]``, as the visualizer draws them.

    Build results from your own arrays with :meth:`create`, which fills defaults for the optional ones.

    Attributes
    ----------
    space : SpaceT
        Space of the coordinates: the size of the image, or the axes and unit of 3D poses.
    """

    space: SpaceT

    @staticmethod
    def create[CreatedSpaceT: CoordinateSpace[object]](
        layout: KeypointLayout,
        space: CreatedSpaceT,
        coordinates: FloatArray,
        scores: FloatArray | None = None,
        is_valid: BoolArray | None = None,
        person_scores: FloatArray | None = None,
        boxes: Boxes2D[FloatArray] | None = None,
        track_ids: IntegerArray | None = None,
        relative_depths: FloatArray | None = None,
    ) -> PoseResult[CreatedSpaceT]:
        """
        Build the poses of one image, filling defaults for the arrays not given.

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
        person_scores : FloatArray | None
            Shape (N,).
        boxes : Boxes2D[FloatArray] | None
            Person boxes of any format, shape (N, 4).
        track_ids : IntegerArray | None
            Shape (N,).
        relative_depths : FloatArray | None
            Shape (N, K).

        Returns
        -------
        PoseResult[CreatedSpaceT]
            The validated poses.

        Raises
        ------
        ValueError
            If ``coordinates`` is not three-dimensional, or the poses are invalid as described for ``Poses``.
        """
        if coordinates.ndim != 3:
            raise ValueError(f"Coordinates must have shape (N, K, D), got {coordinates.shape}.")
        resolved_is_valid: BoolArray = np.isfinite(coordinates).all(axis=-1) if is_valid is None else is_valid
        return PoseResult(
            layout=layout,
            space=space,
            coordinates=coordinates,
            scores=resolved_is_valid.astype(coordinates.dtype) if scores is None else scores,
            is_valid=resolved_is_valid,
            person_scores=person_scores,
            boxes=boxes,
            track_ids=track_ids,
            relative_depths=relative_depths,
        )

    @staticmethod
    def empty[CreatedSpaceT: CoordinateSpace[object]](
        layout: KeypointLayout, space: CreatedSpaceT
    ) -> PoseResult[CreatedSpaceT]:
        """
        Build the result of an image without persons.

        Parameters
        ----------
        layout : KeypointLayout
            Keypoint layout.
        space : CreatedSpaceT
            Space of the coordinates.

        Returns
        -------
        PoseResult[CreatedSpaceT]
            Result with N = 0.
        """
        return PoseResult.create(layout, space, np.zeros((0, layout.size, space.dimension), dtype=np.float64))

    @property
    @override
    def image_indices(self) -> IndexArray:
        """
        Position of each person's image in the batch.

        Returns
        -------
        IndexArray
            N zeros.
        """
        return np.zeros(self.person_count, dtype=np.int64)

    @override
    def select(self, rows: IntegerArray | BoolArray) -> Self:
        self._check_rows(rows)
        return replace(
            self,
            coordinates=self.coordinates[rows],
            scores=self.scores[rows],
            is_valid=self.is_valid[rows],
            person_scores=None if self.person_scores is None else self.person_scores[rows],
            boxes=None if self.boxes is None else self.boxes[rows],
            track_ids=None if self.track_ids is None else self.track_ids[rows],
            relative_depths=None if self.relative_depths is None else self.relative_depths[rows],
        )

    def __len__(self) -> int:
        return self.person_count

    def __repr__(self) -> str:
        return (
            f"PoseResult(layout={self.layout.name!r}, space={self.space!r}, "
            + f"persons={len(self)}, coordinates={self.coordinates.dtype})"
        )

    def points[PointsT](
        self: PoseResult[CoordinateSpace[PointsT]], person_index: int, is_valid_only: bool = True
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
            If ``person_index`` is outside the result.
        """
        if not 0 <= person_index < len(self):
            raise IndexError(f"Person {person_index} is outside a result of {len(self)}.")
        coordinates: FloatArray = self.coordinates[person_index]
        if is_valid_only:
            coordinates = coordinates[self.is_valid[person_index]]
        return self.space.to_points(np.array(coordinates))

    @override
    def _distinct_spaces(self) -> Iterable[SpaceT]:
        return (self.space,)
