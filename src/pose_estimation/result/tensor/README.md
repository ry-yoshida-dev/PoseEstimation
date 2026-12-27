# tensor

## Overview

`estimate_box_tensors`, `estimate_crop_tensors` and `estimate_image_tensors` return `PoseTensors`, the counterpart of `PoseBatch` on the device. It needs PyTorch, so it is not imported with the package.

## Components

| Component | Description |
| --------- | ----------- |
| [batch.py](batch.py) | `PoseTensors`: 2D poses of the persons of many images on the device, as the tensor entry points of the estimators return them. |
