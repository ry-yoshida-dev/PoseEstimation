# bottom_up

## Overview

One-stage estimation of every person in whole images with RTMO. Images are letterboxed to the model input (fill 114, BGR, unnormalized), the graph returns boxes and keypoints after its own suppression, and persons above the score threshold, which must not be below the graph's own, are kept. `estimate_images` returns a `PackedPoseBatch`; `estimate_image_tensors` returns a `PoseTensors` on the device. Keeping persons sizes the result from one mask over all batches, the one place the host waits for the device. `body_parts` in the settings narrows the results to body parts named as in `BodyPart`.

## Components

| Component | Description |
| --------- | ----------- |
| [estimator.py](estimator.py) | `BottomUpPoseEstimator`: Finds every person of whole images together with their keypoints, one model call per batch of images: RTMO. |
| [settings.py](settings.py) | `BottomUpSettings`: Everything needed to load and run a one-stage estimator: the `bottom_up` section of a configuration. |
| [method.py](method.py) | `BottomUpMethod`: Model family of a one-stage estimator, which finds persons and their keypoints in whole images at once. |
| [parameter.py](parameter.py) | `BottomUpParameters`: Base class of the parameters of one bottom-up method: what only that method needs to run and filter its model. |
| [methods/](methods/README.md) | What only one bottom-up method uses. |
