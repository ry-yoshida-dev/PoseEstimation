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
| [layout.py](layout.py) | `KeypointLayout`, the validated description of one format. |
| [layouts/](layouts/README.md) | The concrete layouts and their keypoint enums. |
| [standard_layout.py](standard_layout.py) | `StandardLayout`, the layouts by name for configuration. |
| [side.py](side.py) | `Side`: left, right or center. |
| [lateral_name.py](lateral_name.py) | `LateralName`, the naming convention sides and mirrors are derived from. |
| [edge.py](edge.py) | `Edge`, a skeleton edge between two keypoints. |
| [edge_side_policy.py](edge_side_policy.py) | `EdgeSidePolicy`, how an edge's side follows from its endpoints. |
| [body_part.py](body_part.py) | `BodyPart`, the shared vocabulary of keypoint groups. |
| [group.py](group.py) | `KeypointGroup`, one body part's keypoints and nested parts in a layout. |
| [selector.py](selector.py) | `KeypointReference` and `KeypointSelector`, the ways to name keypoints. |
