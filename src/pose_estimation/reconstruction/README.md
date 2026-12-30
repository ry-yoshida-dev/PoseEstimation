# reconstruction

## Overview

Turns the 2D keypoints and relative depths of RTMW3D into 3D poses in meters. A single image shows neither the size nor the distance of a person, so `SpatialPoseReconstructor` takes the size from the body: it finds the scale at which the arms, legs and torso have the lengths of an average adult of the given stature.

| Given | Result |
| ----- | ------ |
| Nothing else | Poses around the midpoint of the hips (`ROOT_RELATIVE`), without perspective |
| `camera_matrices` | Poses at their place in front of the camera (`CAMERA`), with perspective |
| `camera_matrices` and `root_depths` | The same at measured distances, without assuming a stature |

Sizes and distances follow the stature in proportion: a child reconstructed at the default stature comes out too large and too far away.

## Components

| Component | Description |
| --------- | ----------- |
| [reconstructor.py](reconstructor.py) | `SpatialPoseReconstructor`: Turns 2D poses with relative depths, as RTMW3D returns them, into 3D poses in meters. |
| [body_proportions.py](body_proportions.py) | `BodyProportions`: Lengths of the limbs and the torso of a person, from which the reconstructor tells the scale of a pose. |
