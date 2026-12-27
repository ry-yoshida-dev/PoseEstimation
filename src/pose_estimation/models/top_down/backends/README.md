# backends

## Overview

The choice of backend, and what only one top-down backend uses: its parameters, the `parameters` section of `TopDownSettings`, and the decoder of its output. RTMW and DWPose are RTMPose checkpoints with whole-body keypoints, so they use `backend: rtmpose`.

## Components

| Component | Description |
| --------- | ----------- |
| [backend.py](backend.py) | `TopDownBackend`: Model family of a top-down estimator, which decides how its weights are loaded and its outputs decoded. |
| [parameters.py](parameters.py) | `TopDownParameters`: Base class of the parameters of one top-down backend: what only that backend needs to load and decode its model. |
| [keypoint_decoder.py](keypoint_decoder.py) | `KeypointDecoder`: Turns the raw output of a top-down model into keypoint coordinates; ViTPose and RTMPose have one each. |
| [vitpose/](vitpose/README.md) | ViTPose and ViTPose++: loading with transformers and decoding of heatmaps. |
| [rtmpose/](rtmpose/README.md) | RTMPose, including the RTMW and DWPose checkpoints: ONNX graphs and decoding of SimCC scores. |
