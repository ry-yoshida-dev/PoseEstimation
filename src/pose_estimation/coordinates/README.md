# coordinates

## Overview

Every pose container and result carries the space its coordinates are in, so pixels of images of different sizes, and 3D positions with different origins, axes or units, are never mixed up. The space also fixes the number of coordinates and the Geometry point type.

## Components

| Component | Description |
| --------- | ----------- |
| [space.py](space.py) | `CoordinateSpace`: What the coordinates of a pose mean: pixels of an image or positions in 3D. |
| [spaces/](spaces/README.md) | The two spaces: pixels of an image and positions in 3D. |
| [pixel_origin.py](pixel_origin.py) | `PixelOrigin`: Whether pixel coordinates count from the center or the corner of the first pixel, for drawing on other sizes. |
| [spatial_reference.py](spatial_reference.py) | `SpatialReference`: What the origin of the lifter's 3D poses is attached to: the camera, the world or each person's root joint. |
