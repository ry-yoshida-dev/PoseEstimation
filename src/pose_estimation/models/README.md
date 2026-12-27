# models

## Overview

The three kinds of pose models, each choosing its implementation with a `backend` Enum, whose parameters are a dataclass of their own, mirrored by the presets of [config/](../config/README.md).

## Components

| Component | Description |
| --------- | ----------- |
| [top_down/](top_down/README.md) | Estimates the keypoints of persons whose boxes or crops are given: ViTPose, RTMPose, RTMW and DWPose. |
| [bottom_up/](bottom_up/README.md) | Finds persons and their keypoints in whole images: RTMO. |
| [lifting/](lifting/README.md) | Turns tracked 2D poses into 3D: MotionBERT. |
