from __future__ import annotations

from dataclasses import dataclass

from array_type import FloatArray, Int64Array, UInt8Array


@dataclass(frozen=True)
class SkeletonItems:
    """
    Edges and joints that share one opacity, which the visualizer draws together.

    Attributes
    ----------
    starts : FloatArray
        First endpoint of every edge, shape (M, 2).
    ends : FloatArray
        Second endpoint of every edge, shape (M, 2).
    widths : Int64Array
        Width of every edge in pixels, shape (M,).
    outline_widths : Int64Array
        Width of the outline drawn under every edge, shape (M,).
    edge_colors : UInt8Array
        RGB color of every edge, shape (M, 3).
    centers : FloatArray
        Center of every joint, shape (J, 2).
    radii : FloatArray
        Radius of every joint in pixels, shape (J,).
    outline_radii : FloatArray
        Radius of the outline disc drawn under every joint, shape (J,).
    joint_colors : UInt8Array
        RGB color of every joint, shape (J, 3).
    """

    starts: FloatArray
    ends: FloatArray
    widths: Int64Array
    outline_widths: Int64Array
    edge_colors: UInt8Array
    centers: FloatArray
    radii: FloatArray
    outline_radii: FloatArray
    joint_colors: UInt8Array
