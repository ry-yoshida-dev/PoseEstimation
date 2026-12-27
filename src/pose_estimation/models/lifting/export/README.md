# export

## Overview

Export of MotionBERT checkpoints to an ONNX file, or to a model repository a Triton server serves, which `LifterLoader` then loads instead of the PyTorch model. The exported model takes any number of clips, of any length up to the network's `max_length`.

## Components

| Component | Description |
| --------- | ----------- |
| [manifest.py](manifest.py) | `MotionBertExportManifest`: What `MotionBertExporter` records next to an exported model, from which `LifterLoader` loads it. |
| [onnx/](onnx/README.md) | Export to ONNX. |

## Examples

```python
from dataclasses import replace

from inference_engine import OnnxExportSettings, RuntimeKind, RuntimeSettings

settings = LIFTER_PRESETS.load("lifting/motionbert/h36m")
MotionBertExporter().export(settings, Path("exports/motionbert"))
exported = replace(settings, weights="exports/motionbert", execution=RuntimeSettings(runtime=RuntimeKind.ONNX))
lifter = LifterLoader.load(exported)

MotionBertExporter().export(settings, Path("exports/motionbert_triton"), OnnxExportSettings(runtime=RuntimeKind.TRITON))
```
