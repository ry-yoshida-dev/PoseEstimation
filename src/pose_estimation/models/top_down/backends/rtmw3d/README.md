# rtmw3d

## Overview

RTMW3D is RTMPose for 133 whole-body keypoints with a third row of scores per keypoint, for its depth. Decoding takes the best column and row as for RTMPose, and the best depth bin tells how far the keypoint lies behind the midpoint of the hips, in meters.

OpenMMLab publishes checkpoints only, so the network is part of this package: ported from mmpose for inference, with the parameter names of the checkpoints. Its outputs agree with an ONNX export of the original to 1e-5. It runs with PyTorch, or exported once with ONNX Runtime or Triton.

Depths from a single image are coarse: they tell which arm is in front, but single keypoints, above all hidden ones, can be far off.

## Components

| Component | Description |
| --------- | ----------- |
| [keypoint_decoder.py](keypoint_decoder.py) | `Rtmw3dKeypointDecoder`: Turns the column, row and depth scores of RTMW3D into keypoint coordinates and their depths from the hips. |
| [parameters.py](parameters.py) | `Rtmw3dParameters`: Parameters of RTMW3D: the `parameters` section of `TopDownSettings` with `backend: rtmw3d`. |
| [architecture.py](architecture.py) | `Rtmw3dArchitecture`: Size of the RTMW3D network a checkpoint holds, L or X. |
| [loader.py](loader.py) | `Rtmw3dLoader`: Opens RTMW3D for `TopDownLoader`: a checkpoint run by PyTorch, or its export run by ONNX Runtime or Triton. |
| [network/](network/README.md) | The network. |
| [export/](export/README.md) | Export of checkpoints for ONNX Runtime and Triton. |
