# onnx

## Overview

Export of RTMW3D checkpoints to ONNX, with the export steps of InferenceEngine (`OnnxExportSettings`, `OnnxCheckpointExporter`).

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](exporter.py) | `Rtmw3dExporter`: Exports an RTMW3D checkpoint to ONNX with a dynamic batch size, for ONNX Runtime or a Triton server. |
| [source.py](source.py) | `Rtmw3dOnnxSource`: What is exported of an RTMW3D checkpoint: the network PyTorch runs, from normalized crops to scores. |
