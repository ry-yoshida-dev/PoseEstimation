# onnx

## Overview

Export of MotionBERT checkpoints to ONNX, with the export steps of InferenceEngine (`OnnxExportSettings`, `OnnxCheckpointExporter`).

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](exporter.py) | `MotionBertExporter`: Exports a MotionBERT checkpoint to ONNX, for ONNX Runtime or a Triton server. |
| [source.py](source.py) | `MotionBertOnnxSource`: What is exported of a MotionBERT checkpoint: the network PyTorch runs, from normalized clips to 3D joints. |
