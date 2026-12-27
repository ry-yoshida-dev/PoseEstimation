# onnx

## Overview

Export of ViTPose checkpoints to ONNX, with the export steps of InferenceEngine (`OnnxExportSettings`, `OnnxCheckpointExporter`).

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](exporter.py) | `VitPoseExporter`: Exports a ViTPose or ViTPose++ checkpoint to ONNX with a dynamic batch size, for ONNX Runtime or a Triton server. |
| [source.py](source.py) | `VitPoseOnnxSource`: What is exported of a ViTPose checkpoint: the network PyTorch runs, from normalized crops to heatmaps. |
