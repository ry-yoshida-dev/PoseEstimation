# poses

## Overview

`PoseBatch` holds N poses of one layout as (N, K, D) coordinates with per-keypoint scores, validity and
visibility, and optional person scores, boxes and track ids; arrays are validated and read-only. It is generic in
its `CoordinateSpace`, which fixes the dimension and says how coordinates mirror: pixel coordinates of an image,
or 3D coordinates with an explicit origin, CartesianAxis3D axis convention and length unit.

## Components

| Component | Description |
| --------- | ----------- |
| [batch.py](batch.py) | `PoseBatch`, poses of one image or one track. |
| [packed_batch.py](packed_batch.py) | `PackedPoseBatch`, poses of several images packed along one person axis with offsets, as the estimators return them. |
| [selection.py](selection.py) | `PoseSelection`, sub-arrays for a body part or chosen keypoints. |
| [sequence.py](sequence.py) | `PoseSequence`, batches over video frames, gathered per track for temporal models. |
| [coordinate_space.py](coordinate_space.py) | `CoordinateSpace`, the abstract space of pose coordinates. |
| [coordinate_spaces/](coordinate_spaces/README.md) | The image and 3D spaces. |
| [pixel_origin.py](pixel_origin.py) | `PixelOrigin`, where integer pixel coordinates sit, which decides the flip. |
| [spatial_reference.py](spatial_reference.py) | `SpatialReference`: camera, world or root-relative origin. |
