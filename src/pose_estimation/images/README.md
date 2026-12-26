# images

## Overview

Image inputs of the estimators and their normalization: PIL images and `image_container` containers become RGB arrays or device tensors, and pixels are normalized with each model's mean, standard deviation and channel order (`image_container.ChannelOrder`).

## Components

| Component | Description |
| --------- | ----------- |
| [image_input.py](image_input.py) | `ImageInput`: the image types the NumPy entry points of the estimators accept. |
| [rgb_conversion.py](rgb_conversion.py) | `RgbConversion`: Turns images of any 8-bit mode or channel order into the RGB arrays the estimators work on. |
| [image_tensors.py](image_tensors.py) | `ImageTensors`: Uploads images to the model's device for the top-down and bottom-up estimators. |
| [pixel_normalization.py](pixel_normalization.py) | `PixelNormalization`: Normalizes the pixels an estimator gives its model the way the model was trained: `(pixel - mean) / std`. |
