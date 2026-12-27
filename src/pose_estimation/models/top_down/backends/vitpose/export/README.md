# export

## Overview

Export of ViTPose and ViTPose++ checkpoints to an ONNX file, or to a model repository a Triton server serves, which `TopDownSettings` then run instead of the PyTorch model. Each expert of a ViTPose++ checkpoint is an export of its own.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](exporter.py) | `VitPoseExporter`: Writes the graph and what loading it needs. |
| [manifest.py](manifest.py) | `VitPoseExportManifest`: The record of what was exported, read when the export is loaded. |

## Examples

```python
settings = TOP_DOWN_PRESETS.load("top_down/vitpose/plus_base")
VitPoseExporter().export(settings, Path("exports/vitpose_plus_base"))
estimator = dataclasses.replace(settings, weights="exports/vitpose_plus_base", runtime=RuntimeKind.ONNX).build()

VitPoseExporter().export(settings, Path("exports/vitpose_triton"), GraphExportSettings(runtime=RuntimeKind.TRITON))
```
