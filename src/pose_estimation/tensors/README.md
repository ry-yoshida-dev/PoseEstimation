# tensors

## Overview

What every pose model needs to compute on its device without making the host wait: copies of inputs, constants kept there, the precision of coordinates, and `PoseTensors`, the results the tensor entry points leave there. `PoseTensors.to_packed` copies results into a NumPy `PackedPoseBatch`.

## Components

| Component | Description |
| --------- | ----------- |
| [pose_tensors.py](pose_tensors.py) | `PoseTensors`: 2D poses of several images on the device, as the tensor entry points of the estimators return them. |
| [device_constant.py](device_constant.py) | `DeviceConstant`: Keeps a constant of an estimator, such as the flip order of its keypoints, on the device after the first use. |
| [host_upload.py](host_upload.py) | `HostUpload`: Copies images, boxes and keypoints from the host to the device a pose model runs on. |
| [coordinate_dtype.py](coordinate_dtype.py) | `CoordinateDtype`: Precision keypoint coordinates are computed in on a device: double, except on Apple GPUs, which lack it. |
