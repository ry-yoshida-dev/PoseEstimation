# cropping

## Overview

Affine crops shared by the top-down and bottom-up estimators. `CropRegions` turns boxes in any `Box2DFormat` into the centers and scales of mmpose's `GetBBoxCenterScale` and `TopdownAffine` (padding 1.25, aspect ratio fixed to the model input), or letterboxes whole images as RTMO's `BottomupResize` does. The samplers then cut every crop of every image in one go: `TorchCropper` with one `grid_sample` on the device of the images, `OpenCvCropper` with `cv2.warpAffine` on the host, both bilinear with a constant border.

## Components

| Component | Description |
| --------- | ----------- |
| [crop_alignment.py](crop_alignment.py) | `CropAlignment`: mmpose's standard warp or the unbiased (UDP) warp of ViTPose. |
| [crop_sampler.py](crop_sampler.py) | `CropSampler`: OpenCV on the host or PyTorch on the device. |
| [crop_regions.py](crop_regions.py) | `CropRegions`: centers and scales of crops, their affine maps and the mapping of keypoints back to images. |
| [crop_placement.py](crop_placement.py) | `CropPlacement`: where crops a caller cut out came from, so their keypoints map back to the images exactly. |
| [crop_settings.py](crop_settings.py) | `CropSettings`: the `cropping` section of top-down settings: box padding, pixel alignment and host or device sampler. |
| [input_sampler.py](input_sampler.py) | `InputSampler`: the inputs of regions with the configured sampler, on the host or the device. |
| [torch_cropper.py](torch_cropper.py) | `TorchCropper`: all crops of all images with one `grid_sample` call. |
| [opencv_cropper.py](opencv_cropper.py) | `OpenCvCropper`: crops with `cv2.warpAffine`, as mmpose and rtmlib cut them. |
