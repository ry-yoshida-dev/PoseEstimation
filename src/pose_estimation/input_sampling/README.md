# input_sampling

## Overview

The top-down estimator feeds its model one padded crop per person, the bottom-up estimator a whole letterboxed image. Both are a region of an image resampled to the model's input size, so both use this package to make the input and to map the found keypoints back.

## Components

| Component | Description |
| --------- | ----------- |
| [sampler.py](sampler.py) | `InputSampler`: Makes the inputs of the top-down and bottom-up models: regions cut out of images, with their channels in its order and normalized where it needs it. |
| [regions.py](regions.py) | `InputRegions`: Which part of an image a model input shows: a person for top-down, the whole image for bottom-up estimators. |
| [alignment.py](alignment.py) | `InputAlignment`: Whether a model's input spans pixel edges or pixel centers, by which estimators map keypoints to the image. |
| [library.py](library.py) | `SamplingLibrary`: Which library cuts the inputs of the estimators out of images: OpenCV on the host or PyTorch on the device. |
| [samplers/](samplers/README.md) | Cut the regions out of the images, on the device or on the host. |
