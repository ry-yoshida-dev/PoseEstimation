# samplers

## Overview

The two ways to cut model inputs out of images, chosen by `SamplingLibrary`.

## Components

| Component | Description |
| --------- | ----------- |
| [torch.py](torch.py) | `TorchSampler`: Cuts the inputs of the estimators out of images on the device, all persons of all images in one call. |
| [opencv.py](opencv.py) | `OpenCvSampler`: Cuts the inputs of the estimators out of images on the host, exactly as mmpose does. |
