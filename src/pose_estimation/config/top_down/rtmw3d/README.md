# rtmw3d

## Overview

RTMW3D checkpoints of OpenMMLab (PyTorch runtime, or ONNX Runtime and Triton after an [export](../../../models/top_down/backends/rtmw3d/export/README.md)), COCO-WholeBody 133 with depths at 384x288, trained on Cocktail14 and Human3.6M. The flip test is off, as mmpose evaluates them. Each file holds a `top_down` section with `backend: rtmw3d`.

## Components

| Component | Weights |
| --------- | ------- |
| [l_cocktail14_384x288.yaml](l_cocktail14_384x288.yaml) | `rtmw3d-l-cocktail14-384x288` |
| [x_cocktail14_384x288.yaml](x_cocktail14_384x288.yaml) | `rtmw3d-x-cocktail14-384x288` |
