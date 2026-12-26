from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from array_type import IntegerArray

from ..keypoints import KeypointLayout
from .batch import PoseBatch
from .coordinate_space import CoordinateSpace


@dataclass(frozen=True, eq=False)
class PoseSequence[SpaceT: CoordinateSpace[object]]:
    """
    Poses of consecutive video frames, which ``PoseLifter`` lifts to 3D track by track.

    Persons are linked across frames by their track ids.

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
        track_ids: list[IntegerArray] = []
        for index, frame in enumerate(self.frames):
            if frame.track_ids is None:
                raise ValueError(f"Frame {index} has no track ids.")
            track_ids.append(frame.track_ids)
        return np.unique(np.concatenate(track_ids))
