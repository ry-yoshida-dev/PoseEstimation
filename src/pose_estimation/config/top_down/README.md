# top_down

## Overview

Presets of the top-down backends of [models/top_down/](../../models/top_down/README.md), one folder per `TopDownBackend`; each file holds a `top_down` section built into `TopDownSettings`.

## Components

| Component | Backend | Parameters |
| --------- | ------ | ---------- |
| [vitpose/](vitpose/README.md) | ViTPose, ViTPose++ | `VitPoseParameters` |
| [rtmpose/](rtmpose/README.md) | RTMPose body, Halpe-26 and hand; RTMW and DWPose whole body | `RtmPoseParameters` |
| [rtmw3d/](rtmw3d/README.md) | RTMW3D whole body with depths | `Rtmw3dParameters` |
