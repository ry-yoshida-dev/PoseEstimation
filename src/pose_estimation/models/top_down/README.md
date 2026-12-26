# top_down

## Overview

Top-down estimators: ViTPose and ViTPose++ through transformers, RTMPose, RTMW and DWPose as ONNX graphs. `TopDownSettings` names the `TopDownMethod` and its parameters; one estimator serves every method with four entry points. The NumPy ones return a `PackedPoseBatch`, the tensor ones a `PoseTensors` on the model's device:

| Input | NumPy | Tensors |
| ----- | ----- | ------- |
| Whole images and person boxes in any `Box2DFormat`, packed with offsets | `estimate_boxes` | `estimate_box_tensors` |
| Person crops the caller cut out, with an optional `CropPlacement` | `estimate_crops` | `estimate_crop_tensors` |

Persons of all images are cropped together and run in chunks of `max_batch_size`, mirrored crops included.

## Components

| Component | Description |
| --------- | ----------- |
| [estimator.py](estimator.py) | `TopDownPoseEstimator`: cropping, inference, decoding and placement of keypoints in image pixels. |
| [settings.py](settings.py) | `TopDownSettings`: the `top_down` section of a configuration, built into an estimator. |
| [method.py](method.py) | `TopDownMethod`: ViTPose, RTMPose, RTMW or DWPose, with its parameter type and trained crop alignment. |
| [parameter.py](parameter.py) | `TopDownParameters`: what each method's parameters provide: runtimes, decoder, graph loading and layout check. |
| [methods/](methods/README.md) | The parameters of each method and what only that method uses. |
