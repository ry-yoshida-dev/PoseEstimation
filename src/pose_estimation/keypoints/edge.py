from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Edge:
    """
    Skeleton edge connecting two keypoints of a layout, drawn as a line by visualizers.

    Endpoints are keypoint indices; a layout's keypoint enum members can be given directly because they are
    integers. An edge has no direction for drawing, but ``start`` and ``end`` keep the order of the source
    definition. Its side is not stored: :meth:`KeypointLayout.edge_sides` derives it from the endpoints.

    Parameters
    ----------
    start : int
        Index of the first keypoint.
    end : int
        Index of the second keypoint.

    Raises
    ------
    ValueError
        If an index is negative or both indices are equal.
    """

    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < 0:
            raise ValueError(f"Edge indices must be non-negative, got ({self.start}, {self.end}).")
        if self.start == self.end:
            raise ValueError(f"An edge must connect two different keypoints, got ({self.start}, {self.end}).")

    @property
    def endpoints(self) -> frozenset[int]:
        """
        Unordered endpoints, for comparing edges regardless of direction.

        Returns
        -------
        frozenset[int]
            The two keypoint indices as plain integers.
        """
        return frozenset((int(self.start), int(self.end)))
