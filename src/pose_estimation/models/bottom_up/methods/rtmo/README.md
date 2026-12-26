# rtmo

## Overview

RTMO's ONNX graphs, which end with non-maximum suppression and pad their output with filler rows below its threshold.

The suppression threshold is baked into each exported graph: 0.05 for every catalog RTMO archive (the `score_threshold` of their `detail.json`, with IoU 0.5 and 50 kept boxes), recorded per catalog entry as `OpenMMLabOnnxArchive.nms_score_threshold` and read with `PoseWeightsCatalog.nms_score_threshold`. Persons scored below it never leave the graph, so `score_threshold` must be at least `nms_score_threshold`, and for catalog weights `nms_score_threshold` must equal the recorded value; set it for local graphs exported with another threshold.

## Components

| Component | Description |
| --------- | ----------- |
| [parameter.py](parameter.py) | `RtmoParameters`: kept score threshold, the graph's suppression threshold and the letterbox fill. |
