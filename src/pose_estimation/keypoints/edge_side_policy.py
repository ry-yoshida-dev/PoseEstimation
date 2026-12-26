from __future__ import annotations

from enum import Enum

from .side import Side


class EdgeSidePolicy(Enum):
    """
    Whether the visualizer colors edges between the midline and a side, like neck to shoulder, as that side.

    Endpoints on the same side always give that side, and an edge between the left and the right side is always
    ``CENTER``; the policies differ only for an edge between the midline and one side, such as neck to right
    shoulder.

    Attributes
    ----------
    LATERAL_PRIORITY : str
        A midline-to-side edge takes the lateral side, as mmpose colors thorax to left shoulder in Human3.6M.
    CENTER_PRIORITY : str
        A midline-to-side edge is ``CENTER``, so only edges with both ends on one side are lateral.
    """

    LATERAL_PRIORITY = "lateral_priority"
    CENTER_PRIORITY = "center_priority"

    def resolve(self, start: Side, end: Side) -> Side:
        """
        Side of an edge between keypoints on the given sides.

        Parameters
        ----------
        start : Side
            Side of one endpoint.
        end : Side
            Side of the other endpoint.

        Returns
        -------
        Side
            The side of the edge.
        """
        if start is end:
            return start
        if start.is_lateral and end.is_lateral:
            return Side.CENTER
        match self:
            case EdgeSidePolicy.LATERAL_PRIORITY:
                return start if start.is_lateral else end
            case EdgeSidePolicy.CENTER_PRIORITY:
                return Side.CENTER
