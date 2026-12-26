# cropping

## Overview

The top-down estimator feeds its model one padded crop per person, the bottom-up estimator a whole letterboxed image. Both are a region of an image resampled to the model's input size, so both use this package to cut the input out and to map the found keypoints back.

`InputRegions` follows mmpose: the centers and scales of `GetBBoxCenterScale` and `TopdownAffine` for boxes in any `Box2DFormat`, and the letterbox of `BottomupResize`. Every input of every image is cut in one go, bilinearly with a constant border, by `TorchSampler` with one `grid_sample` on the device of the images or by `OpenCvSampler` with `cv2.warpAffine` on the host.

## Components

| Component | Description |
| --------- | ----------- |
| [sampler.py](sampler.py) | `InputSampler`: Cuts the inputs of the top-down and bottom-up estimators out of images, on the host or on the device. |
| [regions.py](regions.py) | `InputRegions`: Which part of an image a model input shows: a person for top-down, the whole image for bottom-up estimators. |
| [alignment.py](alignment.py) | `InputAlignment`: Whether a model's input spans pixel edges or pixel centers, by which estimators map keypoints to the image. |
| [library.py](library.py) | `SamplingLibrary`: Which library cuts the inputs of the estimators out of images: OpenCV on the host or PyTorch on the device. |
| [opencv_sampler.py](opencv_sampler.py) | `OpenCvSampler`: Cuts the inputs of the estimators out of images on the host, exactly as mmpose does. |
| [torch_sampler.py](torch_sampler.py) | `TorchSampler`: Cuts the inputs of the estimators out of images on the device, all persons of all images in one call. |
