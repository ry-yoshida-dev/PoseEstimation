# top_down

## Overview

Top-down estimators: ViTPose and ViTPose++ through transformers, RTMPose, RTMW and DWPose as ONNX models, and RTMW3D, which also estimates how far each keypoint lies behind the hips (`relative_depths`), from checkpoints. `TopDownSettings` names the `TopDownBackend` and its parameters; one estimator serves every backend with four entry points. The NumPy ones return a `PoseBatch`, the tensor ones a `PoseTensors` on the model's device:

| Input | NumPy | Tensors |
| ----- | ----- | ------- |
| Whole images and person boxes in any `Box2DFormat`, with the rows of each image | `estimate_boxes` | `estimate_box_tensors` |
| Person crops the caller cut out, with an optional `CropPlacement` | `estimate_crops` | `estimate_crop_tensors` |

Row `i` of a result is always the person of box or crop `i`, also when the box is empty, not finite or outside its image: then its keypoints are invalid. Persons of all images are cropped together and run in chunks of `execution.batch_size`, mirrored crops included. The model's raw output is then decoded into keypoint coordinates by the `KeypointDecoder` of its backend. `body_parts` in the settings narrows the results to body parts named as in `BodyPart`.

## Components

| Component | Description |
| --------- | ----------- |
| [estimator.py](estimator.py) | `TopDownPoseEstimator`: Estimates the keypoints of persons one crop at a time: ViTPose, RTMPose, RTMW, DWPose and RTMW3D. |
| [loader.py](loader.py) | `TopDownLoader`: Loads the top-down estimator of its settings, with the model and the output decoder of its backend. |
| [settings.py](settings.py) | `TopDownSettings`: Everything needed to load and run a top-down estimator: the `top_down` section of a configuration. |
| [crop_settings.py](crop_settings.py) | `CropSettings`: How a top-down estimator cuts persons out of images: the `cropping` section of its settings. |
| [crop_placement.py](crop_placement.py) | `CropPlacement`: Where crops the caller cut out come from, for the top-down estimator to return keypoints in image pixels. |
| [crop_keypoints.py](crop_keypoints.py) | `CropKeypoints`: Keypoints within person crops, which the decoders return and the top-down estimator maps to the images. |
| [backends/](backends/README.md) | The choice of backend, and what only one top-down backend uses, output decoding included. |
