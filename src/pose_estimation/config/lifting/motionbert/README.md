# motionbert

## Overview

MotionBERT lifters fine-tuned on Human3.6M: the full model (root-relative output) and Lite (root depth of each clip's first frame set to 0). They run with PyTorch, or with ONNX Runtime and Triton after an [export](../../../models/lifting/backends/motionbert/export/README.md). Each file holds a `lifter` section with `backend: motionbert`.

## Components

| Component | Weights |
| --------- | ------- |
| [h36m.yaml](h36m.yaml) | `motionbert-h36m` |
| [lite_h36m.yaml](lite_h36m.yaml) | `motionbert-lite-h36m` |
