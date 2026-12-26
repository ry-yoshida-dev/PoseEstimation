# rtmo

## Overview

RTMO's ONNX graphs, which end with non-maximum suppression and pad their output with filler rows below its threshold.

The suppression threshold is baked into each exported graph: 0.05 for every catalog RTMO archive (the `score_threshold` of their `detail.json`, with IoU 0.5 and 50 kept boxes), which is the default of `RtmoParameters.nms_score_threshold`, the one place that holds it. Persons scored below it never leave the graph, so `score_threshold` must be at least `nms_score_threshold`; set it for local graphs exported with another threshold.

## Components

| Component | Description |
| --------- | ----------- |
| [parameter.py](parameter.py) | `RtmoParameters`: Parameters of RTMO: the `parameters` section of `BottomUpSettings` with `method: rtmo`. |
