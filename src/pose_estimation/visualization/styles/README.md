# styles

## Overview

Frozen, validated settings of `PoseVisualizer`. `PoseStyle` gathers them, with a preset for tracking.

## Components

| Component | Description |
| --------- | ----------- |
| [pose.py](pose.py) | `PoseStyle`: Appearance of skeletons drawn by `PoseVisualizer`, independent of the image resolution. |
| [size_rule.py](size_rule.py) | `SizeRule`: Size of something the visualizer draws, such as a line, relative to the person and within pixel bounds. |
| [size_reference.py](size_reference.py) | `SizeReference`: How the visualizer measures the length that the drawn sizes of a person are proportional to. |
| [reference_length.py](reference_length.py) | `ReferenceLength`: Length that drawn line widths, joints and labels are proportional to: each person's size or the image's. |
| [confidence_opacity.py](confidence_opacity.py) | `ConfidenceOpacity`: How visibly the visualizer draws a keypoint of a given score: uncertain ones fade, hopeless ones are hidden. |
| [side_palette.py](side_palette.py) | `SidePalette`: Colors of the subject's left side, right side and midline. |
| [color_mode.py](color_mode.py) | `ColorMode`: What decides the color of skeleton edges and joints. |
| [part_scale.py](part_scale.py) | `PartScale`: Size factor for the edges and joints of one body part, such as thinner hands in a whole-body pose. |
| [person_label.py](person_label.py) | `PersonLabel`: Text the visualizer writes next to each person's box. |
