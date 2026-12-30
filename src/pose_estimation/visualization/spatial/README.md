# spatial

## Overview

Draws 3D poses as seen from any side, on a floor with a grid. The view is computed here; the skeletons themselves are drawn by `PoseVisualizer`, so 2D and 3D drawings share one style.

Poses relative to a root all have their hips at the origin and are therefore placed side by side. Poses relative to the camera or the world keep their places.

## Components

| Component | Description |
| --------- | ----------- |
| [visualizer.py](visualizer.py) | `SpatialPoseVisualizer`: Draws the 3D poses of a scene from any side, such as those of RTMW3D or MotionBERT. |
| [view.py](view.py) | `SpatialView`: From where and how large the 3D visualizer shows a scene. |
| [projection.py](projection.py) | `ViewProjection`: Perspective camera of a view, set up so that it shows a whole scene. |
| [floor_grid.py](floor_grid.py) | `FloorGrid`: Round grid on the floor under the poses, which shows their scale and the direction of the view. |
