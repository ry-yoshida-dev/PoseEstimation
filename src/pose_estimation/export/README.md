# export

## Overview

What the exports of every pose model share. The export of each model is with the model: ViTPose in
[vitpose/export/](../models/top_down/backends/vitpose/export/README.md) and MotionBERT in
[lifting/export/](../models/lifting/export/README.md).

## Components

| Component | Description |
| --------- | ----------- |
| [models.py](models.py) | `ExportedPoseModels`: what an export directory records of its model, and how the model is opened again. |

## Examples

```python
exported_models = ExportedVitPoseModels.read(directory)
model, license = exported_models.open_model(directory, execution, weights, model_downloader)
```
