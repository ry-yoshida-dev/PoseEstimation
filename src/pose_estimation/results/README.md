# results

## Overview

The estimators and the lifter return the persons of all images in one batch, one row per person, together with the rows of each image; the poses of one image are a view of it. Boxes, scores, track ids and arrays of other packages, such as embeddings, share the rows, and `select(rows)` applies the rows one step kept to all of them.

A top-down result has exactly one row per given box, in the order of the boxes. A box that shows no part of its image keeps its row, with every keypoint invalid.

RTMW3D also gives `relative_depths`: how far each keypoint lies behind the midpoint of the hips, in meters. They stay beside the 2D coordinates and are None for the other models; `has_relative_depths` of the poses and, before anything is estimated, of the estimator tells which.

To keep some persons, compute their rows and select them; other arrays follow by indexing:

```python
rows = np.flatnonzero(poses.person_scores >= 0.5)
poses, embeddings = poses.select(rows), embeddings[rows]
```

## Components

| Component | Description |
| --------- | ----------- |
| [base.py](base.py) | `Poses`: the arrays and operations `PoseBatch` and `PoseResult` share, validated and read-only. |
| [arrays/](arrays/README.md) | `PoseBatch` and `PoseResult`: the poses of many images and of one, as NumPy arrays. |
| [tensors.py](tensors.py) | `PoseTensors`: `PoseBatch` left on the device, as the tensor entry points return it. It needs PyTorch, so it is not imported with the package. |
| [selected_keypoints.py](selected_keypoints.py) | `SelectedKeypoints`: keypoints of one body part, or chosen ones, taken out of poses by `select_keypoints`. |
