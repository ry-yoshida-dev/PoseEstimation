# rtmo

## Overview

RTMO one-stage ONNX graphs, COCO-17, letterboxed BGR input with the score threshold 0.1 of RTMO's `test_cfg`, above the 0.05 of the suppression inside every graph, which `RtmoParameters.nms_score_threshold` holds by default and the presets therefore leave out. Each file holds a `bottom_up` section with `backend: rtmo`.

## Components

| Component | Weights |
| --------- | ------- |
| [l_body7_640x640.yaml](l_body7_640x640.yaml) | `rtmo-l-body7-640x640` |
| [m_body7_640x640.yaml](m_body7_640x640.yaml) | `rtmo-m-body7-640x640` |
| [s_body7_640x640.yaml](s_body7_640x640.yaml) | `rtmo-s-body7-640x640` |
| [t_body7_416x416.yaml](t_body7_416x416.yaml) | `rtmo-t-body7-416x416` |
