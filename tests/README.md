# tests

## Overview

Unit tests; they need no network and no model weights.

## Components

| Component | Description |
| --------- | ----------- |
| [mmpose_reference.py](mmpose_reference.py) | Names, links, swap pairs and sigmas copied from mmpose's dataset configs. |
| [test_layouts.py](test_layouts.py) | Every standard layout: sizes, names, edges, connectivity, flips, sides, body parts and agreement with mmpose and OpenPose. |
| [test_keypoint_layout.py](test_keypoint_layout.py) | `KeypointLayout` validation and lookups on toy layouts. |
| [test_naming.py](test_naming.py) | `Side`, `LateralName`, `BodyPart` mirrors and `EdgeSidePolicy`. |
| [test_coordinate_spaces.py](test_coordinate_spaces.py) | Image and 3D spaces: mirroring, pixel origins, units, roots and boxes. |
| [test_pose_batch.py](test_pose_batch.py) | `PoseBatch` validation, defaults, selection, subsets, flips, bounds and Geometry conversion. |
| [test_pose_sequence.py](test_pose_sequence.py) | `PoseSequence` validation and per-track gathering. |
| [test_conversion.py](test_conversion.py) | Every preset conversion, derived and missing keypoints, score policies and rule validation. |
| [test_object_keypoint_similarity.py](test_object_keypoint_similarity.py) | OKS against a port of pycocotools. |
| [test_package_import.py](test_package_import.py) | Importing the package loads no deep-learning, OpenCV or drawing module; visualization names load on access. |
| [synthetic_scene.py](synthetic_scene.py) | `SyntheticScene`: standing persons, spread poses and gradients that scale exactly with the image. |
| [test_visualization_styles.py](test_visualization_styles.py) | Size rules, references, confidence opacity, labels, palettes and `PoseStyle` validation and presets. |
| [test_skeleton.py](test_skeleton.py) | Part scales for whole-body and standalone layouts, and side, instance and body-part colors for every layout. |
| [test_pose_visualizer.py](test_pose_visualizer.py) | Resolution independence, hidden and faded keypoints, pixel mapping, boxes, labels, image kinds and every layout. |
