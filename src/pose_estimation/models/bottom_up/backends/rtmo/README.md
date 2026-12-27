# rtmo

## Overview

RTMO finds persons and their keypoints in one pass. Images are letterboxed to the model input (fill 114, BGR, unnormalized), the ONNX graph returns boxes and keypoints after its own non-maximum suppression, padded with filler rows below its threshold, and persons above the score threshold are kept. `estimate_images` returns a `PoseBatch` and `estimate_image_tensors` a `PoseTensors`, both with box, score and pose of a person on the same row. Finding the persons to keep sizes the result, the one place the host waits for the device.

The suppression threshold is baked into each exported graph: 0.05 for every catalog RTMO archive (the `score_threshold` of their `detail.json`, with IoU 0.5 and 50 kept boxes), which is the default of `RtmoParameters.nms_score_threshold`, the one place that holds it. Persons scored below it never leave the graph, so `score_threshold` must be at least `nms_score_threshold`; set it for local graphs exported with another threshold.

## Components

| Component | Description |
| --------- | ----------- |
| [output.py](output.py) | `RtmoOutput`: The two outputs of an RTMO graph, by their names in mmdeploy's ONNX exports, which `RtmoPoseEstimator` reads. |
| [parameters.py](parameters.py) | `RtmoParameters`: Parameters of RTMO: the `parameters` section of `BottomUpSettings` with `backend: rtmo`. |
| [estimator.py](estimator.py) | `RtmoPoseEstimator`: Runs RTMO, which finds every person of whole images together with their keypoints in one model call. |
