from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from array_type import FloatArray, IndexArray
from cartesian_axis import Axis, CartesianCoordinateSystem
from image_drawing import Canvas, DrawerConfig, LineStyle
from PIL import Image

from ...coordinates import ImageCoordinateSpace, SpatialCoordinateSpace, SpatialReference
from ...results import PoseResult
from ..style import PoseStyle
from ..visualizer import PoseVisualizer
from .floor_grid import FloorGrid
from .projection import ViewProjection
from .view import SpatialView


@dataclass(frozen=True, kw_only=True)
class SpatialPoseVisualizer:
    """
    Draws the 3D poses of a scene from any side, such as those of RTMW3D or MotionBERT.

    Nearer edges cover farther ones. Poses relative to a root have no place in the scene and are drawn side by side.

    The handedness of the coordinate system tells which way its axes point. When right, up and forward cannot all be
    positive, Y as the vertical axis points down, as in OpenCV's cameras, and Z keeps pointing up while the lateral axis
    points left, as in Plotly.

    Attributes
    ----------
    view : SpatialView
        Direction, image size and colors of the scene.
    style : PoseStyle
        Appearance of the skeletons, as for ``PoseVisualizer``.
    drawer : image_drawing.DrawerConfig
        Rendering backend and its settings; by default ``PillowDrawer()``.
    """

    view: SpatialView = field(default_factory=SpatialView)
    style: PoseStyle = field(default_factory=PoseStyle)
    drawer: DrawerConfig = field(default_factory=DrawerConfig)

    def draw(self, poses: PoseResult[SpatialCoordinateSpace], *, labels: Sequence[str] | None = None) -> Image.Image:
        """
        Draw the poses of one image.

        Parameters
        ----------
        poses : PoseResult[SpatialCoordinateSpace]
            3D poses in any coordinate system and unit.
        labels : Sequence[str] | None
            Text above each person, overriding the style's ``person_label``; empty strings draw nothing.

        Returns
        -------
        PIL.Image.Image
            RGB image of the size of the view; without valid keypoints only the background.

        Raises
        ------
        ValueError
            If ``labels`` do not hold one text per person.
        """
        if labels is not None and len(labels) != len(poses):
            raise ValueError(f"labels must hold one text per person ({len(poses)}). got {len(labels)}")
        view: SpatialView = self.view
        background: Image.Image = Image.new("RGB", (view.width, view.height), view.background_color.value)
        if not poses.is_valid.any():
            return background
        points: FloatArray = self._scene_points(poses)
        located: FloatArray = points[poses.is_valid]
        projection: ViewProjection = ViewProjection.around(view, located)
        visualizer: PoseVisualizer = PoseVisualizer(style=self.style, backend=self.drawer.build())
        canvas: Canvas[Image.Image] = Canvas.open(background, drawer=visualizer.drawer)
        if view.is_floor_drawn:
            grid: FloorGrid = FloorGrid.under(projection.center, projection.radius, float(located[:, 1].max()))
            line: LineStyle = LineStyle(
                color=view.floor_color, thickness=max(1, round(min(view.width, view.height) / 500))
            )
            canvas.draw_segments(projection.project(grid.starts)[0], projection.project(grid.ends)[0], line)
        pixels, depths = projection.project(points)
        # Farther persons are drawn first.
        nearest_last: IndexArray = np.argsort(-np.where(poses.is_valid, depths, -np.inf).max(axis=1), kind="stable")
        seen: PoseResult[ImageCoordinateSpace] = PoseResult.create(
            poses.layout,
            ImageCoordinateSpace(width=view.width, height=view.height),
            pixels,
            scores=poses.scores,
            is_valid=poses.is_valid & np.isfinite(pixels).all(axis=2),
            person_scores=poses.person_scores,
            track_ids=np.arange(len(poses), dtype=np.int64) if poses.track_ids is None else poses.track_ids,
            relative_depths=depths,
        ).select(nearest_last)
        ordered_labels: list[str] | None = None if labels is None else [labels[int(row)] for row in nearest_last]
        return visualizer.draw_on(canvas, seen, labels=ordered_labels).render()

    @classmethod
    def _scene_points(cls, poses: PoseResult[SpatialCoordinateSpace]) -> FloatArray:
        """
        Keypoints in the axes right, down and forward, NaN where not valid, with poses relative to a root side by side.
        """
        system: CartesianCoordinateSystem = poses.space.coordinate_system
        axes: list[int] = [axis.to_index for axis in (system.right, system.up, system.forward)]
        coordinates: FloatArray = np.where(poses.is_valid[:, :, np.newaxis], poses.coordinates, np.nan)
        points: FloatArray = coordinates[:, :, axes].astype(np.float64)
        # Right, up and forward are left-handed, so a right-handed system in this order reverses one of its axes.
        is_axis_reversed: bool = (float(np.linalg.det(np.eye(3)[axes])) > 0.0) == system.is_right_handed
        if not is_axis_reversed or system.up is not Axis.Y:
            points[:, :, 1] *= -1.0
            points[:, :, 0] *= -1.0 if is_axis_reversed else 1.0
        if poses.space.reference is SpatialReference.ROOT_RELATIVE and len(poses) > 1:
            is_known: FloatArray = np.isfinite(points)
            left: FloatArray = np.where(is_known, points, np.inf).min(axis=1)
            right: FloatArray = np.where(is_known, points, -np.inf).max(axis=1)
            widths: FloatArray = np.where(poses.is_valid.any(axis=1), right[:, 0] - left[:, 0], 0.0)
            spacing: float = 1.25 * float(widths.max())
            points[:, :, 0] += (np.arange(len(poses)) * spacing)[:, np.newaxis]
        return points
