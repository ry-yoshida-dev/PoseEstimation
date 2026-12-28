# keypoints

## Overview

A `KeypointLayout` describes one pose format. Its order comes from an `IntEnum` whose values are the indices, so
`CocoKeypoint.RIGHT_ELBOW` indexes arrays directly, while conversions, visualizers and other generic code use the
layout object. Everything a layout derives (sides, flip pairs, edge sides, resolved body parts) is computed from
the names and validated at construction, so a new format, such as Sapiens' 308 keypoints or an animal layout, is
one data module in [layouts/](layouts/README.md) plus a `StandardLayout` member.

Names are snake_case and side-prefixed (`left_*`, `right_*`) from the subject's perspective; every lateral name
must have its mirror in the layout.

## Components

| Component | Description |
| --------- | ----------- |
| [layout.py](layout.py) | `KeypointLayout`: What each keypoint index of a pose format means, for every pose, estimator and drawing. |
| [standard_layout.py](standard_layout.py) | `StandardLayout`: The keypoint formats of this package by name, for choosing one in the settings of an estimator. |
| [body_part.py](body_part.py) | `BodyPart`: Names, such as `right_arm`, by which users choose the keypoints an estimator returns or a pose selects. |
| [selector.py](selector.py) | `KeypointSelector`: what `select_keypoints` takes: a body part, one keypoint of the layout's enum, or several. |
| [group.py](group.py) | `KeypointGroup`: Defines one body part of a layout: its own keypoints plus the parts nested in it. |
| [layout_restriction.py](layout_restriction.py) | `LayoutRestriction`: Which keypoints of a whole format a layout narrowed to body parts keeps, for estimators to narrow results. |
| [edge.py](edge.py) | `Edge`: Line of a skeleton between two keypoints of a layout, which the visualizer draws. |
| [edge_side_policy.py](edge_side_policy.py) | `EdgeSidePolicy`: Whether the visualizer colors edges between the midline and a side, like neck to shoulder, as that side. |
| [side.py](side.py) | `Side`: Body side of a keypoint, body part or skeleton edge, from the subject's own perspective. |
| [lateral_name_parser.py](lateral_name_parser.py) | `LateralNameParser`: Derives the side and the mirror image of a keypoint from its name, for layouts and the flip test. |
| [layouts/](layouts/README.md) | The eight keypoint formats and their keypoint enums. |
