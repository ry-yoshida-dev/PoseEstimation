# conversion

## Overview

A `LayoutConversion` derives each target keypoint as the average of source keypoints, or leaves it missing.
Derived keypoints are valid only when all their sources are and score as the weakest, missing ones get NaN coordinates and score 0, and
rules that merely stand in for a keypoint the source lacks are marked approximate and applied only on request.

## Components

| Component | Description |
| --------- | ----------- |
| [layout_conversion.py](layout_conversion.py) | `LayoutConversion`: Converts poses between keypoint formats, such as COCO poses to the Human3.6M poses the lifter takes. |
| [derived_keypoint.py](derived_keypoint.py) | `DerivedKeypoint`: Computes one keypoint for `LayoutConversion` from another format, such as the pelvis from both hips. |
| [presets/](presets/README.md) | Ready-made conversions between the keypoint formats of this package. |
