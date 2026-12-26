from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray, IntegerArray

from ..keypoints import KeypointLayout
from .batch import PoseBatch
from .coordinate_space import CoordinateSpace


@dataclass(frozen=True, eq=False)
class PoseSequence[SpaceT: CoordinateSpace[object]]:
    """
    Pose batches of consecutive video frames, sharing one layout and one coordinate space.

    Persons are linked across frames by their track ids; :meth:`track` gathers one of them into the (T, K, D)
    arrays that temporal models such as 3D pose lifters take.

    Parameters
    ----------
    frames : tuple[PoseBatch[SpaceT], ...]
        One batch per frame, in time order; a frame without persons is an empty batch.

    Raises
    ------
    ValueError
        If there are no frames, or frames differ in layout or space.
    """

    frames: tuple[PoseBatch[SpaceT], ...]

    def __post_init__(self) -> None:
        if not self.frames:
            raise ValueError("A pose sequence needs at least one frame.")
        first: PoseBatch[SpaceT] = self.frames[0]
        for index, frame in enumerate(self.frames):
            if frame.layout is not first.layout:
                raise ValueError(f"Frame {index} uses layout {frame.layout.name!r}, not {first.layout.name!r}.")
            if frame.space != first.space:
                raise ValueError(f"Frame {index} uses space {frame.space!r}, not {first.space!r}.")

    def __len__(self) -> int:
        return len(self.frames)

    def __iter__(self) -> Iterator[PoseBatch[SpaceT]]:
        return iter(self.frames)

    def __getitem__(self, index: int) -> PoseBatch[SpaceT]:
        return self.frames[index]

    @property
    def layout(self) -> KeypointLayout:
        """
        Keypoint layout of every frame.

        Returns
        -------
        KeypointLayout
            The shared layout.
        """
        return self.frames[0].layout

    @property
    def space(self) -> SpaceT:
        """
        Coordinate space of every frame.

        Returns
        -------
        SpaceT
            The shared space.
        """
        return self.frames[0].space

    def _frame_track_ids(self) -> list[IntegerArray]:
        track_ids: list[IntegerArray] = []
        for index, frame in enumerate(self.frames):
            if frame.track_ids is None:
                raise ValueError(f"Frame {index} has no track ids.")
            track_ids.append(frame.track_ids)
        return track_ids

    def track_ids(self) -> IntegerArray:
        """
        Every track id that appears in the sequence.

        Returns
        -------
        IntegerArray
            Sorted unique ids.

        Raises
        ------
        ValueError
            If a frame has no track ids.
        """
        return np.unique(np.concatenate(self._frame_track_ids()))

    def track(self, track_id: int) -> PoseBatch[SpaceT]:
        """
        One person over every frame, as a batch whose rows are the T frames.

        Frames where the person is absent have no valid keypoints, NaN coordinates, zero scores and, when the
        frames carry them, NaN person scores and boxes.

        Parameters
        ----------
        track_id : int
            Identity of the person.

        Returns
        -------
        PoseBatch[SpaceT]
            Batch of T rows; it has no ``track_ids``, since ids must be unique within a batch.

        Raises
        ------
        ValueError
            If a frame has no track ids.
        KeyError
            If the person appears in no frame.
        """
        frame_track_ids: list[IntegerArray] = self._frame_track_ids()
        frame_count: int = len(self.frames)
        first: PoseBatch[SpaceT] = self.frames[0]
        coordinates: FloatArray = np.full(
            (frame_count, first.layout.size, first.dimension), np.nan, dtype=first.coordinates.dtype
        )
        scores: FloatArray = np.zeros((frame_count, first.layout.size), dtype=first.scores.dtype)
        is_valid: BoolArray = np.zeros((frame_count, first.layout.size), dtype=np.bool_)
        is_visible: BoolArray = np.zeros_like(is_valid)
        is_person_scored: bool = all(frame.person_scores is not None for frame in self.frames)
        is_boxed: bool = all(frame.boxes is not None for frame in self.frames)
        person_scores: FloatArray = np.full(frame_count, np.nan)
        boxes: FloatArray = np.full((frame_count, 4), np.nan)
        is_found: bool = False
        for time, (frame, ids) in enumerate(zip(self.frames, frame_track_ids, strict=True)):
            rows = np.flatnonzero(ids == track_id)
            if rows.size == 0:
                continue
            is_found = True
            row: int = int(rows[0])
            coordinates[time] = frame.coordinates[row]
            scores[time] = frame.scores[row]
            is_valid[time] = frame.is_valid[row]
            is_visible[time] = frame.is_visible[row]
            if frame.person_scores is not None:
                person_scores[time] = frame.person_scores[row]
            if frame.boxes is not None:
                boxes[time] = frame.boxes[row]
        if not is_found:
            raise KeyError(f"Track {track_id} appears in no frame.")
        return PoseBatch(
            layout=first.layout,
            space=first.space,
            coordinates=coordinates,
            scores=scores,
            is_valid=is_valid,
            is_visible=is_visible,
            person_scores=person_scores if is_person_scored else None,
            boxes=boxes if is_boxed else None,
        )
