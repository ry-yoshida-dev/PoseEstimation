# motionbert

## Overview

MotionBERT checkpoints, built as a DSTformer port and run with PyTorch.

## Components

| Component | Description |
| --------- | ----------- |
| [parameter.py](parameter.py) | `MotionBertParameters`: architecture, normalization, flip test, root handling and clip length. |
| [architecture.py](architecture.py) | `MotionBertArchitecture`: the DSTformer shape of a checkpoint. |
| [network/](network/README.md) | The DSTformer port and checkpoint reader. |
