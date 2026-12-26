# visualization

## Overview

`PoseVisualizer` draws 2D poses of any keypoint layout through ImageDrawing, so the result does not depend on the
image resolution: every size is a ratio of a reference length (by default each person's diagonal), clamped to pixel
bounds. Edges are colored by body side, person or body part, laid over a dark outline, joints over edges, faded by
keypoint score, and drawn finer for hands and face. It needs the `visualization` extra.

## Components

| Component | Description |
| --------- | ----------- |
| [visualizer.py](visualizer.py) | `PoseVisualizer`: draws poses, boxes and labels on PIL images, arrays or open canvases. |
| [visualizer_config.py](visualizer_config.py) | `PoseVisualizerConfig`: a style and a drawing backend as a configuration section, built into a visualizer. |
| [style_config.py](style_config.py) | `PoseStyleConfig`: `PoseStyle` in plain values (hex colors, palette preset, part scales by name) for YAML or Hydra. |
| [styles/](styles/README.md) | `PoseStyle` and the rules, palettes and enums it is made of. |
| [skeleton.py](skeleton.py) | `Skeleton`: a layout's edges, size factors and colors for one style. |
| [person_geometry.py](person_geometry.py) | `PersonGeometry`: keypoints in canvas pixels, opacities, reference lengths and boxes per person. |
| [skeleton_items.py](skeleton_items.py) | `SkeletonItems`: the edges and joints of one opacity level, ready to draw. |
| [pixel_mapping.py](pixel_mapping.py) | `PixelMapping`: from a pose space's pixels to the pixel centers of the image drawn on. |
| [rgb_colors.py](rgb_colors.py) | `RGBColors`: color containers to per-item RGB arrays. |
