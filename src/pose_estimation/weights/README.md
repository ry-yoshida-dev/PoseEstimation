# weights

## Overview

Where model weights come from. `POSE_WEIGHTS` is the `model_downloader.ModelCatalog` of every packaged checkpoint: sources, SHA-256 digests, archive members, formats, the weights license, the training datasets whose terms join it, and origin. Estimator settings name these weights or a local path, and `ModelDownloader.resolve` downloads and checks them.

## Components

| Component | Description |
| --------- | ----------- |
| [pose_weights.py](pose_weights.py) | `POSE_WEIGHTS`: the catalog of the packaged checkpoints. |
| [tables/](tables/README.md) | The checkpoint tables of each source. |
| [openmmlab_onnx_archive.py](openmmlab_onnx_archive.py) | `OpenMmlabOnnxArchive`: one ONNX SDK zip of OpenMMLab, turned into catalog weights. |
