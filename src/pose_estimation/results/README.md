# results

## Overview

The estimators and the lifter return the persons of all images in one batch, one row per person, together with the rows of each image; the poses of one image are a view of it. Boxes, scores, track ids and arrays of other packages, such as embeddings, share the rows, and `select(rows)` applies the rows one step kept to all of them.

A top-down result has exactly one row per given box, in the order of the boxes. A box that shows no part of its image keeps its row, with every keypoint invalid.

To keep some persons, compute their rows and select them; other arrays follow by indexing:

```python
rows = np.flatnonzero(poses.person_scores >= 0.5)
poses, embeddings = poses.select(rows), embeddings[rows]
```

## Components

| Component | Description |
| --------- | ----------- |
| [batch.py](batch.py) | `PoseBatch`: the main output, one array per field over the persons of many images, and the `Sequence` of its images' `PoseResult`s. |
| [image.py](image.py) | `PoseResult`: poses of one image, such as `batch[i]`, as the visualizer draws them. |
| [rows.py](rows.py) | `PoseRows`: the arrays and operations `PoseBatch` and `PoseResult` share, validated and read-only. |
| [selected_keypoints.py](selected_keypoints.py) | `SelectedKeypoints`: keypoints of one body part, or chosen ones, taken out of poses by `select_keypoints`. |
| [tensors.py](tensors.py) | `PoseTensors`: `PoseBatch` left on the device, as the tensor entry points return it. It needs PyTorch, so it is not imported with the package. |
