# pose_estimation

## Overview

Estimates the keypoints of persons in images, lifts them to 3D, converts them between keypoint formats and draws them. The package root re-exports the public API of the sub-packages below. Visualization and estimation names are imported on first access, so importing the package needs NumPy only; drawing needs the `visualization` extra, the estimators the `estimation` extra (and `onnx` for the ONNX graphs).

## Components

| Component | Description |
| --------- | ----------- |
| [keypoints/](keypoints/README.md) | What each keypoint index means in the eight supported pose formats, and the body parts to select by name. |
| [coordinates/](coordinates/README.md) | What the coordinates of a pose mean: pixels of an image or positions in 3D. |
| [result/](result/README.md) | What the estimators and the lifter return: poses with their scores, boxes and coordinate space, as NumPy arrays or tensors. |
| [conversion/](conversion/README.md) | Turns poses of one keypoint format into another, such as COCO into the Human3.6M input of the lifter. |
| [visualization/](visualization/README.md) | Draws poses on images; needs the `visualization` extra. |
| [models/](models/README.md) | The pose models: top-down (ViTPose, RTMPose, RTMW, DWPose), bottom-up (RTMO) and 2D-to-3D lifting (MotionBERT). |
| [input_sampling/](input_sampling/README.md) | Turns images into normalized model inputs, person crops or whole letterboxed images, and maps keypoints back; for the top-down and bottom-up estimators. |
| [runtime/](runtime/README.md) | Loading and common properties of a pose model, shared by the three kinds. |
| [weights/](weights/README.md) | Where the weights of every pose model are downloaded from, with digests and licenses. |
| [config/](config/README.md) | One YAML preset per checkpoint, for Hydra and the command line. |
| [cli/](cli/README.md) | The `pose-estimate` command. |
| [config.py](config.py) | `PoseConfig`: Everything an application configures for pose estimation, read from one Hydra or YAML file. |
| [presets.py](presets.py) | `TOP_DOWN_PRESETS`, `BOTTOM_UP_PRESETS` and `LIFTER_PRESETS`: load the settings of a checkpoint by name, with `dictconfig_handler.PresetCatalog`. |
