# conversion

## Overview

A `LayoutConversion` derives each target keypoint as a weighted average of source keypoints, or leaves it missing.
Derived keypoints are valid only when all their sources are, missing ones get NaN coordinates and score 0, and
rules that merely stand in for a keypoint the source lacks are marked approximate and applied only on request.

## Components

| Component | Description |
| --------- | ----------- |
| [layout_conversion.py](layout_conversion.py) | `LayoutConversion`, compiled to a weight matrix and applied to a `PoseBatch`. |
| [derived_keypoint.py](derived_keypoint.py) | `DerivedKeypoint`, the rule for one target keypoint. |
| [derived_score_policy.py](derived_score_policy.py) | `DerivedScorePolicy`, how derived keypoints combine source scores. |
| [presets/](presets/README.md) | Ready-made conversions between the standard layouts. |
