# models

## Overview

The three kinds of pose models, each a method family switched by a `method` Enum whose parameters are a dataclass of their own, mirrored by the presets of [config/](../config/README.md).

## Components

| Component | Description |
| --------- | ----------- |
| [top_down/](top_down/README.md) | ViTPose, RTMPose, RTMW and DWPose estimators of persons in boxes or crops. |
| [bottom_up/](bottom_up/README.md) | RTMO estimator of every person in whole images. |
| [lifting/](lifting/README.md) | MotionBERT lifting of 2D tracks to 3D. |
