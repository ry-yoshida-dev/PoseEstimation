# tensors

## Overview

Device tensors of the estimators: the results of the tensor entry points, packed along one person axis with CSR offsets computed on the device, and the means of keeping work on the device without making the host wait: constants uploaded once per device, host values copied without a stream synchronization, and the coordinate type of each device. `PoseTensors.to_packed` copies results into a NumPy `PackedPoseBatch`.

## Components

| Component | Description |
| --------- | ----------- |
| [pose_tensors.py](pose_tensors.py) | `PoseTensors`: keypoints, scores, validity, offsets, boxes in a stated `Box2DFormat` and person scores as tensors. |
| [device_constant.py](device_constant.py) | `DeviceConstant`: a constant tensor uploaded once per device and dtype. |
| [host_upload.py](host_upload.py) | `HostUpload`: host values to a device through pinned memory, without a synchronization. |
| [coordinate_dtype.py](coordinate_dtype.py) | `CoordinateDtype`: `float64` coordinates, `float32` on MPS. |
