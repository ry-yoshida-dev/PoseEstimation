# motionbert

## Overview

MotionBERT checkpoints, built as a DSTformer port and run with PyTorch.

## Components

| Component | Description |
| --------- | ----------- |
| [parameter.py](parameter.py) | `MotionBertParameters`: Parameters of MotionBERT: the `parameters` section of `LifterSettings` with `method: motionbert`. |
| [architecture.py](architecture.py) | `MotionBertArchitecture`: Size of the MotionBERT network a checkpoint holds, the `architecture` section of its parameters. |
| [network/](network/README.md) | The MotionBERT network and the reader of its checkpoints. |
