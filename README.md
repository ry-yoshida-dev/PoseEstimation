# PoseEstimation

## Overview

`pose_estimation` defines what a human pose is, independently of any model: keypoint layouts that map indices to
body parts, skeleton edges with body sides for drawing, named and nested body parts (right arm within arms within
the upper body), data-defined conversion between layouts, typed, validated 2D and 3D pose containers, and a
resolution-independent pose visualizer. The core needs NumPy only; drawing is the optional `visualization` extra.

| Layout | Enum | Keypoints | Body parts | OKS sigmas | Source |
| ------ | ---- | --------- | ---------- | ---------- | ------ |
| `COCO_17` | `CocoKeypoint` | 17 | body, arms, legs, head, torso | yes | mmpose `coco.py` |
| `COCO_WHOLEBODY_133` | `WholeBodyKeypoint` | 133: body, feet, face, both hands | body parts, feet, hands, face contours | yes | mmpose `coco_wholebody.py` |
| `HALPE_26` | `HalpeKeypoint` | 26: COCO, head, neck, hip, feet | body parts, feet | yes | mmpose `halpe26.py` |
| `MPII_16` | `MpiiKeypoint` | 16 | body, arms, legs, head, torso | mmpose's | mmpose `mpii.py` |
| `HUMAN36M_17` | `Human36mKeypoint` | 17, the 3D lifter skeleton | body, arms, legs, head, torso | no | mmpose `h36m.py` |
| `OPENPOSE_BODY_25` | `Body25Keypoint` | 25: COCO, neck, mid-hip, feet | body parts, feet | no | OpenPose `02_output.md` |
| `HAND_21` | `HandKeypoint` | 21: wrist and four points per finger | hand, fingers | yes | mmpose `coco_wholebody_hand.py` |
| `FACE_68` | `FaceKeypoint` | 68 iBUG facial landmarks | face contours | yes | mmpose `coco_wholebody_face.py` |

Left and right are always the subject's own, as in COCO, including the face landmarks and hands. Sides and
left-right flip pairs are derived from the keypoint names (`left_*` mirrors `right_*`), never written as separate
tables. See [keypoints/](src/pose_estimation/keypoints/README.md) for adding a layout,
[conversion/](src/pose_estimation/conversion/README.md) for the layout conversions, and
[poses/](src/pose_estimation/poses/README.md) for the containers and coordinate spaces, and
[visualization/](src/pose_estimation/visualization/README.md) for drawing.

## Installation

```bash
pip install .                   # keypoints, poses, conversion and metrics
pip install ".[visualization]"  # plus PoseVisualizer (Pillow and OpenCV through ImageDrawing)
```

## Usage

Index arrays type-safely with a layout's enum, or select body parts by name:

```python
import numpy as np

from pose_estimation import COCO_17, BodyPart, CocoKeypoint, ImageCoordinateSpace, PoseBatch

coordinates = np.random.default_rng(0).uniform(0.0, 400.0, (2, 17, 2))  # e.g. a detector's (N, 17, 2) output
poses = PoseBatch.create(COCO_17, ImageCoordinateSpace(width=640, height=480), coordinates)
right_elbows = poses.coordinates[:, CocoKeypoint.RIGHT_ELBOW]
right_arm = poses.select(BodyPart.RIGHT_ARM)  # coordinates (N, 3, 2), scores, validity
flipped = poses.flip_horizontal()  # mirrored, with left and right keypoints swapped
```

Draw poses on a PIL image or an array; line widths, joints and labels are ratios of each person's size, so the
drawing looks the same at every resolution. Edges are colored by body side over a dark outline and fade with the
keypoint scores:

```python
from image_drawing import ChannelOrder

from pose_estimation import PoseStyle, PoseVisualizer

drawing = PoseVisualizer().draw(pil_image, poses)  # a new PIL image
tracked = PoseVisualizer(PoseStyle.tracking()).draw(bgr_frame, poses, channel_order=ChannelOrder.BGR)
```

Without the visualizer, walk the edges with any drawing function:

```python
for edge, side in zip(COCO_17.edges, COCO_17.edge_sides()):
    draw_line(poses.coordinates[0, edge.start], poses.coordinates[0, edge.end], color=COLORS[side])
```

Convert 2D COCO detections for a Human3.6M 3D lifter; keypoints COCO cannot express stay missing unless the
lifter's approximations are requested:

```python
from pose_estimation import COCO_TO_HUMAN36M, DerivedScorePolicy

lifter_input = COCO_TO_HUMAN36M.apply(poses, score_policy=DerivedScorePolicy.MINIMUM, is_approximation_allowed=True)
```

Describe 3D coordinates explicitly:

```python
from cartesian_axis import SoftwareCoordinateSystem
from units import LengthUnit, MetricPrefix

from pose_estimation import HUMAN36M_17, SpatialCoordinateSpace, SpatialReference

space = SpatialCoordinateSpace(
    reference=SpatialReference.ROOT_RELATIVE,
    coordinate_system=SoftwareCoordinateSystem.OPENCV.coordinate_system,
    length_unit=LengthUnit.M,
    length_prefix=MetricPrefix.MILLI,
    root_name="root",
)
joints = np.zeros((1, 17, 3))  # e.g. a lifter's (N, 17, 3) output in millimeters
poses_3d = PoseBatch.create(HUMAN36M_17, space, joints)
```
