# vitpose

## Overview

ViTPose and ViTPose++ checkpoints loaded with transformers from safetensors and run with PyTorch, decoded from unbiased heatmaps.

## Components

| Component | Description |
| --------- | ----------- |
| [parameter.py](parameter.py) | `VitPoseParameters`: local `config.json`, expert, DARK refinement, kernel size and flipped-heatmap shift. |
| [expert.py](expert.py) | `VitPoseExpert`: the ViTPose++ dataset expert and the keypoint layout it predicts. |
| [graph.py](graph.py) | `VitPoseGraph`: a transformers ViTPose model loaded strictly from safetensors, running the chosen expert. |
