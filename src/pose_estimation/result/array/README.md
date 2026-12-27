# array

## Overview

`PoseBatch` is the main output: arrays over all persons, and the `Sequence` of its images' `PoseResult`s. Both are generic in their `CoordinateSpace` and share the operations of `PoseRows`; arrays are validated and read-only.

To keep some persons, compute their rows and select them; other arrays follow by indexing:

```python
rows = np.flatnonzero(poses.person_scores >= 0.5)
poses, embeddings = poses.select(rows), embeddings[rows]
```

## Components

| Component | Description |
| --------- | ----------- |
| [batch.py](batch.py) | `PoseBatch`: Poses of the persons of many images in one array per field, the main output of the estimators and the lifter. |
| [image.py](image.py) | `PoseResult`: Poses of the persons of one image, such as `batch[i]`, as the visualizer draws them. |
| [rows.py](rows.py) | `PoseRows`: Poses as NumPy arrays with one row per person: what the poses of a batch and of one image share. |
| [selection.py](selection.py) | `PoseSelection`: Keypoints of one body part, or chosen ones, taken out of poses by `PoseBatch.select_keypoints`. |
