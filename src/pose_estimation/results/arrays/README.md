# arrays

## Overview

Poses as NumPy arrays on the host. Both types are `Poses`, so selecting persons or keypoints works the same on either.

## Components

| Component | Description |
| --------- | ----------- |
| [batch.py](batch.py) | `PoseBatch`: the main output, one array per field over the persons of many images, and the `Sequence` of its images' `PoseResult`s. |
| [image.py](image.py) | `PoseResult`: poses of one image, such as `batch[i]`, as the visualizer draws them. |
