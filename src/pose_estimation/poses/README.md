# poses

## Overview

`PoseBatch` holds N poses of one layout as (N, K, D) coordinates with per-keypoint scores and
validity, and optional person scores, boxes and track ids; arrays are validated and read-only. It is generic in
its `CoordinateSpace`, which fixes the dimension: pixel coordinates of an image, or 3D coordinates with an explicit origin, CartesianAxis3D axis convention and length unit.

## Components

| Component | Description |
| --------- | ----------- |
| [batch.py](batch.py) | `PoseBatch`: Poses of the persons of one image, as conversions, the lifter and the visualizer take them. |
| [packed_batch.py](packed_batch.py) | `PackedPoseBatch`: 2D poses of the persons of several images, as the NumPy entry points of the estimators return them. |
| [selection.py](selection.py) | `PoseSelection`: Keypoints of one body part, or chosen ones, taken out of a pose batch by `PoseBatch.select`. |
| [sequence.py](sequence.py) | `PoseSequence`: Poses of consecutive video frames, which `PoseLifter` lifts to 3D track by track. |
| [coordinate_space.py](coordinate_space.py) | `CoordinateSpace`: What the coordinates of a pose mean: pixels of an image or positions in 3D. |
| [coordinate_spaces/](coordinate_spaces/README.md) | The two spaces: image pixels and 3D. |
| [pixel_origin.py](pixel_origin.py) | `PixelOrigin`: Whether pixel coordinates count from the center or the corner of the first pixel, for drawing on other sizes. |
| [spatial_reference.py](spatial_reference.py) | `SpatialReference`: What the origin of the lifter's 3D poses is attached to: the camera, the world or each person's root joint. |
