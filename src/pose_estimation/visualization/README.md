# visualization

## Overview

`PoseVisualizer` draws 2D poses of any keypoint layout through ImageDrawing, so the result does not depend on the
image resolution: every size is a ratio of a reference length (by default each person's diagonal), clamped to pixel
bounds. Edges are colored by body side, person or body part, laid over a dark outline, joints over edges, faded by
keypoint score, and drawn finer for hands and face. It needs the `visualization` extra.

## Components

| Component | Description |
| --------- | ----------- |
| [visualizer.py](visualizer.py) | `PoseVisualizer`: Draws 2D poses of any keypoint layout on images, looking the same at every resolution. |
| [visualizer_config.py](visualizer_config.py) | `PoseVisualizerConfig`: `PoseVisualizer` as a section of a YAML or Hydra configuration. |
| [style_config.py](style_config.py) | `PoseStyleConfig`: `PoseStyle` as a section of a YAML or Hydra configuration, with colors and body parts as text. |
| [styles/](styles/README.md) | Everything about the look of drawn poses that can be configured. |
| [skeleton.py](skeleton.py) | `Skeleton`: Colors and relative line widths the visualizer draws the edges and joints of a layout with. |
| [person_geometry.py](person_geometry.py) | `PersonGeometry`: Where and how large the visualizer draws every person. |
| [skeleton_items.py](skeleton_items.py) | `SkeletonItems`: Edges and joints that share one opacity, which the visualizer draws together. |
| [pixel_mapping.py](pixel_mapping.py) | `PixelMapping`: Maps keypoints from the image a pose was estimated on to the image the visualizer draws on. |
