# top_down

## Overview

Top-down estimators: ViTPose and ViTPose++ through transformers, RTMPose, RTMW and DWPose as ONNX graphs. `TopDownSettings` names the `TopDownMethod` and its parameters; one estimator serves every method with four entry points. The NumPy ones return a `PackedPoseBatch`, the tensor ones a `PoseTensors` on the model's device:

| Input | NumPy | Tensors |
| ----- | ----- | ------- |
| Whole images and person boxes in any `Box2DFormat`, packed with offsets | `estimate_boxes` | `estimate_box_tensors` |
| Person crops the caller cut out, with an optional `CropPlacement` | `estimate_crops` | `estimate_crop_tensors` |

Persons of all images are cropped together and run in chunks of `max_batch_size`, mirrored crops included. The model's raw output is then decoded into keypoint coordinates by the `KeypointDecoder` of its method. `body_parts` in the settings narrows the results to body parts named as in `BodyPart`.

## Components

| Component | Description |
| --------- | ----------- |
| [estimator.py](estimator.py) | `TopDownPoseEstimator`: Estimates the keypoints of persons one crop at a time: ViTPose, RTMPose, RTMW and DWPose. |
| [settings.py](settings.py) | `TopDownSettings`: Everything needed to load and run a top-down estimator: the `top_down` section of a configuration. |
| [crop_settings.py](crop_settings.py) | `CropSettings`: How a top-down estimator cuts persons out of images: the `cropping` section of its settings. |
| [crop_placement.py](crop_placement.py) | `CropPlacement`: Where crops the caller cut out come from, for the top-down estimator to return keypoints in image pixels. |
| [method.py](method.py) | `TopDownMethod`: Model family of a top-down estimator, which decides how its weights are loaded and its outputs decoded. |
| [parameter.py](parameter.py) | `TopDownParameters`: Base class of the parameters of one top-down method: what only that method needs to load and decode its model. |
| [keypoint_decoder.py](keypoint_decoder.py) | `KeypointDecoder`: Turns the raw output of a top-down model into keypoint coordinates; ViTPose and RTMPose have one each. |
| [crop_keypoints.py](crop_keypoints.py) | `CropKeypoints`: Keypoints within person crops, which the decoders return and the top-down estimator maps to the images. |
| [methods/](methods/README.md) | What only one top-down method uses, output decoding included. |
