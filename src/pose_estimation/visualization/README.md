# visualization

## Overview

`PoseVisualizer` draws 2D poses of any keypoint layout through ImageDrawing, so the result does not depend on the
image resolution: every size is a ratio of a reference length (by default each person's diagonal), clamped to pixel
bounds. Edges are colored by body side, person or body part and fade with the keypoint scores; joints lie over them
in the color of their score. Both have a dark outline and are drawn finer for hands and face. It needs the `visualization` extra.

`SpatialPoseVisualizer` draws 3D poses from any side in the same style.

## Components

| Component | Description |
| --------- | ----------- |
| [visualizer.py](visualizer.py) | `PoseVisualizer`: Draws 2D poses of any keypoint layout on images, looking the same at every resolution. |
| [config.py](config.py) | `PoseVisualizerConfig`: `PoseVisualizer` as a section of a YAML or Hydra configuration. |
| [skeleton.py](skeleton.py) | `Skeleton`: Colors and relative line widths the visualizer draws the edges and joints of a layout with. |
| [person_geometry.py](person_geometry.py) | `PersonGeometry`: Where and how large the visualizer draws every person. |
| [spatial/](spatial/README.md) | Drawing of 3D poses from any side, on a floor with a grid. |
| [style/](style/README.md) | Everything about the look of drawn poses that can be configured. |
