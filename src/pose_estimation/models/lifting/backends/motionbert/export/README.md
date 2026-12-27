# export

## Overview

Export of MotionBERT checkpoints to an ONNX file, or to a model repository a Triton server serves, which `LifterSettings` then run instead of the PyTorch model. The graph takes any number of clips, of any length up to the network's `max_length`.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](exporter.py) | `MotionBertExporter`: Writes the graph and what loading it needs. |
| [manifest.py](manifest.py) | `MotionBertExportManifest`: The record of what was exported, read when the export is loaded. |

## Examples

```python
settings = LIFTER_PRESETS.load("lifting/motionbert/h36m")
MotionBertExporter().export(settings, Path("exports/motionbert"))
lifter = dataclasses.replace(settings, weights="exports/motionbert", runtime=RuntimeKind.ONNX).build()

MotionBertExporter().export(
    settings, Path("exports/motionbert_triton"), GraphExportSettings(runtime=RuntimeKind.TRITON)
)
```
