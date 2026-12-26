# bottom_up

## Overview

One-stage estimation of every person in whole images with RTMO. Images are letterboxed to the model input (fill 114, BGR, unnormalized), the graph returns boxes and keypoints after its own suppression, and persons above the score threshold, which must not be below the graph's own, are kept. `estimate_images` returns a `PackedPoseBatch`; `estimate_image_tensors` returns a `PoseTensors` on the device. Keeping persons sizes the result from one mask over all batches, the one place the host waits for the device.

## Components

| Component | Description |
| --------- | ----------- |
| [estimator.py](estimator.py) | `BottomUpPoseEstimator`: letterboxing, inference and mapping of boxes and keypoints to image pixels. |
| [settings.py](settings.py) | `BottomUpSettings`: the `bottom_up` section of a configuration, built into an estimator. |
| [method.py](method.py) | `BottomUpMethod`: RTMO, with its parameter type. |
| [parameter.py](parameter.py) | `BottomUpParameters`: what each method's parameters provide: runtimes, weights check and estimator. |
| [methods/](methods/README.md) | The parameters of each method. |
