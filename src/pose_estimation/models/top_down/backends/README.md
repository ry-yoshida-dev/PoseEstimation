# backends

## Overview

The choice of backend, and what only one top-down backend uses: its parameters, the `parameters` section of `TopDownSettings`, and the decoder of its output. RTMW and DWPose are RTMPose checkpoints with whole-body keypoints, so they use `backend: rtmpose`.

## Components

| Component | Description |
| --------- | ----------- |
| [backend.py](backend.py) | `TopDownBackend`: Model family of a top-down estimator, which decides how its weights are loaded and its outputs decoded. |
| [keypoint_decoder.py](keypoint_decoder.py) | `KeypointDecoder`: Turns the raw output of a top-down model into keypoint coordinates; ViTPose, RTMPose and RTMW3D have one each. |
| [vitpose/](vitpose/README.md) | ViTPose and ViTPose++: loading with transformers and decoding of heatmaps. |
| [rtmpose/](rtmpose/README.md) | RTMPose, including the RTMW and DWPose checkpoints: ONNX models and decoding of SimCC scores. |
| [rtmw3d/](rtmw3d/README.md) | RTMW3D: the network, loading of its checkpoints, export, and decoding of SimCC scores with depths. |
