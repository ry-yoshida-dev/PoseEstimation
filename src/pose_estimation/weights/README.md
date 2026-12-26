# weights

## Overview

Where model weights come from. `POSE_WEIGHTS` is the `model_downloader.ModelCatalog` of every packaged checkpoint: sources, SHA-256 digests, archive members, formats, the weights license, the training datasets whose terms join it, and origin. Estimator settings name these weights or a local path, and `ModelDownloader.resolve` downloads and checks them.

## Components

| Component | Description |
| --------- | ----------- |
| [pose_weights.py](pose_weights.py) | `POSE_WEIGHTS`: every checkpoint the presets name, which `ModelDownloader` fetches and verifies. |
| [tables/](tables/README.md) | The checkpoints per source, which `POSE_WEIGHTS` collects. |
| [openmmlab_onnx_archive.py](openmmlab_onnx_archive.py) | `OpenMmlabOnnxArchive`: Describes one pose model OpenMMLab publishes as an ONNX graph in a zip, for `POSE_WEIGHTS`. |
