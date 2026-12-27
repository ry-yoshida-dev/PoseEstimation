# result

## Overview

The estimators and the lifter return the persons of all images in one batch, one row per person, together with the rows of each image; the poses of one image are a view of it. Boxes, scores, track ids and arrays of other packages, such as embeddings, share the rows, and `select(rows)` applies the rows one step kept to all of them.

A top-down result has exactly one row per given box, in the order of the boxes. A box that shows no part of its image keeps its row, with every keypoint invalid.

## Components

| Component | Description |
| --------- | ----------- |
| [array/](array/README.md) | Poses as NumPy arrays: of many images packed, and of one image. |
| [tensor/](tensor/README.md) | Poses left on the device, for a pipeline that goes on there. |
