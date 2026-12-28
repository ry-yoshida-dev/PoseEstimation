# style

## Overview

Frozen, validated settings of `PoseVisualizer`. `PoseStyle` gathers them, with a preset for tracking, and is built directly from the `visualizer.style` section of a configuration.

## Components

| Component | Description |
| --------- | ----------- |
| [appearance.py](appearance.py) | `PoseStyle`: Appearance of skeletons drawn by `PoseVisualizer`, independent of the image resolution. |
| [size_rule.py](size_rule.py) | `SizeRule`: Size of something the visualizer draws, such as a line, relative to the person and within pixel bounds. |
| [part_scales.py](part_scales.py) | `PartScales`: Size factors of the edges and joints of the body parts with small details, such as thinner hands in a whole body. |
| [confidence_opacity.py](confidence_opacity.py) | `ConfidenceOpacity`: How visibly the visualizer draws a keypoint of a given score: uncertain ones fade, hopeless ones are hidden. |
| [confidence_palette.py](confidence_palette.py) | `ConfidencePalette`: Colors that tell the score of a keypoint: a continuous scale through evenly spaced colors. |
| [color_mode.py](color_mode.py) | `ColorMode`: What decides the color of skeleton edges, and of joints that are not colored by confidence. |
| [side_palette.py](side_palette.py) | `SidePalette`: Colors of the subject's left side, right side and midline. |
| [person_label.py](person_label.py) | `PersonLabel`: Text the visualizer writes next to each person's box. |
