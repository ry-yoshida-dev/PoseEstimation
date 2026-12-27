# vitpose

## Overview

ViTPose and ViTPose++ (transformers; PyTorch runtime, or ONNX Runtime and Triton after an [export](../../../models/top_down/backends/vitpose/export/README.md)), COCO-17 at 256x192 with the UDP warp and the DARK refinement of the ViTPose repository. The ViTPose++ presets use the COCO expert (`expert: coco`). Each file holds a `top_down` section with `backend: vitpose`.

## Components

| Component | Weights |
| --------- | ------- |
| [base.yaml](base.yaml) | `vitpose-base` |
| [base_coco_aic_mpii.yaml](base_coco_aic_mpii.yaml) | `vitpose-base-coco-aic-mpii` |
| [base_simple.yaml](base_simple.yaml) | `vitpose-base-simple` |
| [plus_base.yaml](plus_base.yaml) | `vitpose-plus-base` |
| [plus_huge.yaml](plus_huge.yaml) | `vitpose-plus-huge` |
| [plus_large.yaml](plus_large.yaml) | `vitpose-plus-large` |
| [plus_small.yaml](plus_small.yaml) | `vitpose-plus-small` |
