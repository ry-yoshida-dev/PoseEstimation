# styles

## Overview

Frozen, validated settings of `PoseVisualizer`. `PoseStyle` gathers them, with presets for tracking, uniform sizing
and flat drawing.

## Components

| Component | Description |
| --------- | ----------- |
| [pose.py](pose.py) | `PoseStyle` and the default palette. |
| [size_rule.py](size_rule.py) | `SizeRule`: a size as a ratio of the reference length, clamped to pixels. |
| [size_reference.py](size_reference.py) | `SizeReference`: how each person's reference length is measured. |
| [reference_length.py](reference_length.py) | `ReferenceLength`: per pose, image diagonal or fixed pixels. |
| [confidence_opacity.py](confidence_opacity.py) | `ConfidenceOpacity`: score threshold and score-to-opacity mapping. |
| [side_palette.py](side_palette.py) | `SidePalette`: colors of the left side, right side and midline. |
| [color_mode.py](color_mode.py) | `ColorMode`: color by side, instance or body part. |
| [part_scale.py](part_scale.py) | `PartScale`: size factor of one body part, such as the hands. |
| [box_shape.py](box_shape.py) | `BoxShape`: full rectangles or corner brackets. |
| [person_label.py](person_label.py) | `PersonLabel`: track id and score labels. |
