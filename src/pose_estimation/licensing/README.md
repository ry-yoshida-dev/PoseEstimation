# licensing

## Overview

Licensing of the packaged weights: the license they are published under combined with the terms of every dataset they were trained on, declared in `license_kit.DatasetTerms` (COCO, the pose, face, hand and motion datasets, and the ImageNet-1K pre-training). Terms that restrict only the data leave the weights unspecified; 300W and AMASS forbid commercial use of models trained on them.

## Components

| Component | Description |
| --------- | ----------- |
| [training_data.py](training_data.py) | `TrainingData`: a weights license combined with the terms of its datasets. |
