# pose_estimation

## Overview

The package root re-exports the public API of the sub-packages below; the visualization names are imported on first
access, so importing the package needs NumPy only.

## Components

| Component | Description |
| --------- | ----------- |
| [keypoints/](keypoints/README.md) | Keypoint layouts: order, names, sides, skeleton edges, body parts and OKS sigmas. |
| [poses/](poses/README.md) | Validated pose containers and the coordinate spaces they are expressed in. |
| [conversion/](conversion/README.md) | Data-defined conversion of poses between layouts, with ready-made conversions. |
| [metrics/](metrics/README.md) | Object Keypoint Similarity. |
| [visualization/](visualization/README.md) | Resolution-independent pose drawing; needs the `visualization` extra. |
| [read_only_array.py](read_only_array.py) | Read-only views of the arrays immutable value types store. |
