from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Self, overload, override

import numpy as np
from array_type import BoolArray, FloatArray, IndexArray, IntegerArray
from array_utility import RowGroups
from geometry.planar import Boxes2D

from ...coordinates import CoordinateSpace
from ...keypoints import KeypointLayout
from ..base import Poses, SpaceT
from .image import PoseResult


@dataclass(frozen=True, eq=False, kw_only=True)
class PoseBatch(Poses[SpaceT], Sequence[PoseResult[SpaceT]]):
    """
    Poses of the persons of many images in one array per field, the main output of the estimators and the lifter.

    The persons of all images follow one another, as the model computed them, so that conversion, filtering and lifting
    run once over all images instead of once per image. ``row_groups`` tells which rows belong to which image, and any
    number of further arrays with one row per person share it. A batch is also the ``Sequence`` of its images'
    ``PoseResult``s: ``len`` counts images, and indexing or iterating views the arrays without copying.

    The images may be the frames of a video: with ``track_ids``, a batch of consecutive frames is what the lifter
    takes.

    Attributes
    ----------
    row_groups : RowGroups
        Rows of each image: group ``i`` holds the persons of image ``i``.
    spaces : tuple[SpaceT, ...]
        Space of the coordinates of each image, length B.

    Raises
    ------
    ValueError
        If ``row_groups`` does not divide the N rows among the B images.
    """

    row_groups: RowGroups
    spaces: tuple[SpaceT, ...]

    @override
    def __post_init__(self) -> None:
        expected: tuple[int, int] = (len(self.spaces), self.person_count)
        if (self.row_groups.group_count, self.row_groups.row_count) != expected:
            raise ValueError(
                f"row_groups must divide {expected[1]} persons among {expected[0]} images. "
                + f"got {self.row_groups.row_count} among {self.row_groups.group_count}"
            )
        super().__post_init__()

    @staticmethod
    def from_results[ResultSpaceT: CoordinateSpace[object]](
        results: Sequence[PoseResult[ResultSpaceT]],
    ) -> PoseBatch[ResultSpaceT]:
        """
        Pack the poses of single images, such as the tracked frames of a video, into one batch.

        Parameters
        ----------
        results : Sequence[PoseResult[ResultSpaceT]]
            Poses of one layout, one result per image; boxes in another format than the first ones are converted to it.

        Returns
        -------
        PoseBatch[ResultSpaceT]
            The results in their order.

        Raises
        ------
        ValueError
            If ``results`` is empty, the results differ in layout, or only some results with persons have person scores,
            boxes, track ids or relative depths.
        """
        if not results:
            raise ValueError("at least one result is required.")
        layout: KeypointLayout = results[0].layout
        if any(result.layout is not layout for result in results):
            raise ValueError(f"the results to join must share the layout {layout.name}.")
        # An image without persons has nothing to say about them, so it need not hold empty arrays.
        filled: list[PoseResult[ResultSpaceT]] = [result for result in results if len(result)] or [results[0]]
        for name in ("person_scores", "boxes", "track_ids", "relative_depths"):
            if len({getattr(result, name) is None for result in filled}) > 1:
                raise ValueError(f"every result with persons must have {name}, or none.")
        person_scores: list[FloatArray] = [r.person_scores for r in filled if r.person_scores is not None]
        boxes: list[Boxes2D[FloatArray]] = [result.boxes for result in filled if result.boxes is not None]
        track_ids: list[IntegerArray] = [result.track_ids for result in filled if result.track_ids is not None]
        depths: list[FloatArray] = [result.relative_depths for result in filled if result.relative_depths is not None]
        return PoseBatch(
            layout=layout,
            coordinates=np.concatenate([result.coordinates for result in filled]),
            scores=np.concatenate([result.scores for result in filled]),
            is_valid=np.concatenate([result.is_valid for result in filled]),
            person_scores=np.concatenate(person_scores) if person_scores else None,
            boxes=Boxes2D.concatenate(boxes) if boxes else None,
            track_ids=np.concatenate(track_ids) if track_ids else None,
            relative_depths=np.concatenate(depths) if depths else None,
            row_groups=RowGroups.from_counts(np.array([len(result) for result in results], dtype=np.int64)),
            spaces=tuple(result.space for result in results),
        )

    @property
    @override
    def image_indices(self) -> IndexArray:
        """
        Position of each person's image in the batch.

        Returns
        -------
        IndexArray
            Read-only, non-decreasing image indices, shape (N,).
        """
        return self.row_groups.group_indices

    @override
    def select(self, rows: IntegerArray | BoolArray) -> Self:
        self._check_rows(rows)
        row_groups: RowGroups = RowGroups.from_group_indices(self.image_indices[rows], len(self))
        return self._with_rows(rows, row_groups, self.spaces)

    @override
    def __len__(self) -> int:
        return len(self.spaces)

    @overload
    def __getitem__(self, index: int) -> PoseResult[SpaceT]: ...

    @overload
    def __getitem__(self, index: slice) -> PoseBatch[SpaceT]: ...

    @override
    def __getitem__(self, index: int | slice) -> PoseResult[SpaceT] | PoseBatch[SpaceT]:
        """
        Give the poses of one image, or the batch of a range of images.

        Parameters
        ----------
        index : int | slice
            Image position, negative from the end, or a slice of positions.

        Returns
        -------
        PoseResult[SpaceT] | PoseBatch[SpaceT]
            For an integer, the image's poses as views of the packed arrays; for a slice, a batch of those images.

        Raises
        ------
        IndexError
            If an integer is outside the batch.
        """
        if isinstance(index, slice):
            rows, row_groups = self.row_groups.select_groups(np.arange(len(self), dtype=np.int64)[index])
            return self._with_rows(rows, row_groups, self.spaces[index])
        position: int = index + len(self) if index < 0 else index
        own: slice = self.row_groups.rows_of(position)
        return PoseResult(
            layout=self.layout,
            coordinates=self.coordinates[own],
            scores=self.scores[own],
            is_valid=self.is_valid[own],
            person_scores=None if self.person_scores is None else self.person_scores[own],
            boxes=None if self.boxes is None else self.boxes[own],
            track_ids=None if self.track_ids is None else self.track_ids[own],
            relative_depths=None if self.relative_depths is None else self.relative_depths[own],
            space=self.spaces[position],
        )

    @override
    def __iter__(self) -> Iterator[PoseResult[SpaceT]]:
        for position in range(len(self)):
            yield self[position]

    def __repr__(self) -> str:
        return (
            f"PoseBatch(layout={self.layout.name!r}, images={len(self)}, persons={self.person_count}, "
            + f"coordinates={self.coordinates.dtype})"
        )

    @override
    def _distinct_spaces(self) -> Iterable[SpaceT]:
        # Images of a video usually share one object, so each is checked once.
        return {id(space): space for space in self.spaces}.values()

    def _with_rows(self, rows: IntegerArray | BoolArray, row_groups: RowGroups, spaces: tuple[SpaceT, ...]) -> Self:
        return replace(
            self,
            coordinates=self.coordinates[rows],
            scores=self.scores[rows],
            is_valid=self.is_valid[rows],
            person_scores=None if self.person_scores is None else self.person_scores[rows],
            boxes=None if self.boxes is None else self.boxes[rows],
            track_ids=None if self.track_ids is None else self.track_ids[rows],
            relative_depths=None if self.relative_depths is None else self.relative_depths[rows],
            row_groups=row_groups,
            spaces=spaces,
        )
