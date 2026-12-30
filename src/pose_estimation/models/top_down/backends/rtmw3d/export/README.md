# export

## Overview

Export of RTMW3D checkpoints to an ONNX file, or to a model repository a Triton server serves, which `TopDownLoader` then loads instead of the PyTorch model.

## Components

| Component | Description |
| --------- | ----------- |
| [models.py](models.py) | `ExportedRtmw3dModels`: What `Rtmw3dExporter` records next to an exported model, from which `TopDownLoader` loads it. |
| [onnx/](onnx/README.md) | Export to ONNX. |

## Examples

```python
from dataclasses import replace

from inference_engine import RuntimeKind
from model_downloader import WeightsSettings

settings = TOP_DOWN_PRESETS.load("top_down/rtmw3d/l_cocktail14_384x288")
Rtmw3dExporter().export(settings, Path("exports/rtmw3d_l"))
exported = replace(
    settings,
    weights=WeightsSettings(name="exports/rtmw3d_l"),
    execution=replace(settings.execution, runtime=RuntimeKind.ONNX),
)
estimator = TopDownLoader.load(exported)
```
