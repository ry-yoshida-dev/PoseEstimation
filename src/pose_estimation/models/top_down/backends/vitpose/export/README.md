# export

## Overview

Export of ViTPose and ViTPose++ checkpoints to an ONNX file, or to a model repository a Triton server serves, which `TopDownLoader` then loads instead of the PyTorch model. Each expert of a ViTPose++ checkpoint is an export of its own.

## Components

| Component | Description |
| --------- | ----------- |
| [manifest.py](manifest.py) | `VitPoseExportManifest`: What `VitPoseExporter` records next to an exported model, from which `TopDownLoader` loads it. |
| [onnx/](onnx/README.md) | Export to ONNX. |

## Examples

```python
from dataclasses import replace

from inference_engine import OnnxExportSettings, RuntimeKind, RuntimeSettings

settings = TOP_DOWN_PRESETS.load("top_down/vitpose/plus_base")
VitPoseExporter().export(settings, Path("exports/vitpose_plus_base"))
exported = replace(settings, weights="exports/vitpose_plus_base", execution=RuntimeSettings(runtime=RuntimeKind.ONNX))
estimator = TopDownLoader.load(exported)

VitPoseExporter().export(
    settings, Path("exports/vitpose_plus_base_triton"), OnnxExportSettings(runtime=RuntimeKind.TRITON)
)
```
