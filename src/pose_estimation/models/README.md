# models

## Overview

The three kinds of pose models. Each has a settings dataclass, a section of a configuration; a loader, which turns the settings into a ready object with `load(settings, model_downloader)`; and that object, the estimator or lifter. Only top-down estimators have several backends to choose from.

## Components

| Component | Description |
| --------- | ----------- |
| [model.py](model.py) | `PoseModel`: What the estimators and the lifter have in common: settings, model, license, device and keypoint layout. |
| [input_sampler.py](input_sampler.py) | `InputSampler`: Makes the inputs of the top-down and bottom-up models from images: cropped by ImageTools, channels in the model's order, normalized where it needs it. |
| [published_onnx_loader.py](published_onnx_loader.py) | `PublishedOnnxModelLoader`: Loads the models OpenMMLab publishes as ONNX files: RTMPose, RTMW, DWPose and RTMO. |
| [export_manifest.py](export_manifest.py) | `PoseExportManifest`: What an export directory of a pose model records, and how its model is opened again: ViTPose and MotionBERT. |
| [top_down/](top_down/README.md) | Estimates the keypoints of persons whose boxes or crops are given: ViTPose, RTMPose, RTMW and DWPose. |
| [bottom_up/](bottom_up/README.md) | Finds persons and their keypoints in whole images: RTMO. |
| [lifting/](lifting/README.md) | Turns tracked 2D poses into 3D: MotionBERT. |
