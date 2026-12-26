# weights

## Overview

Where model weights come from and how they are checked. `PoseWeightsCatalog` declares every packaged checkpoint as `model_downloader` weights: sources, SHA-256 digests, archive members, formats, licensing (the weights license combined with the terms of the training data) and origin. `WeightsResolver` downloads catalog weights through `ModelDownloader`, checking the intended use before anything is fetched, or takes local files.

## Components

| Component | Description |
| --------- | ----------- |
| [pose_weights_catalog.py](pose_weights_catalog.py) | `PoseWeightsCatalog`: lookup of the packaged checkpoints by name. |
| [tables/](tables/README.md) | The checkpoint tables of each source. |
| [openmmlab_onnx_archive.py](openmmlab_onnx_archive.py) | `OpenMmlabOnnxArchive`: one ONNX SDK zip of OpenMMLab, turned into catalog weights. |
| [weights_resolver.py](weights_resolver.py) | `WeightsResolver`: catalog names or local paths to files, with the use assessment. |
| [resolved_weights.py](resolved_weights.py) | `ResolvedWeights`: the local files and the assessment. |
| [downloader_choice.py](downloader_choice.py) | `DownloaderChoice`: the caller's `ModelDownloader`, or one made from hub settings and a use policy. |
