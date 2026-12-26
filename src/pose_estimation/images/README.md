# images

## Overview

Image inputs of the estimators and their normalization: PIL images and `image_container` containers become RGB arrays or device tensors, and pixels are normalized with each model's mean, standard deviation and channel order (`image_container.ChannelOrder`).

## Components

| Component | Description |
| --------- | ----------- |
| [image_input.py](image_input.py) | `ImageInput`: the image types the NumPy entry points accept. |
| [rgb_conversion.py](rgb_conversion.py) | `RgbConversion`: any input to an 8-bit RGB array, transparency composited over white. |
| [image_tensors.py](image_tensors.py) | `ImageTensors`: inputs or arrays to (3, H, W) `uint8` tensors on a device. |
| [pixel_normalization.py](pixel_normalization.py) | `PixelNormalization`: mean, standard deviation and channel order of a model's inputs. |
