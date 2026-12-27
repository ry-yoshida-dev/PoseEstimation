# spaces

## Overview

The kinds of coordinates poses can have, each a `CoordinateSpace`.

## Components

| Component | Description |
| --------- | ----------- |
| [image.py](image.py) | `ImageCoordinateSpace`: Says that pose coordinates are pixels (x, y) of an image of a known size, for estimators and the visualizer. |
| [spatial.py](spatial.py) | `SpatialCoordinateSpace`: Says that pose coordinates are 3D, with their origin, axes and unit, as the lifter returns them. |
