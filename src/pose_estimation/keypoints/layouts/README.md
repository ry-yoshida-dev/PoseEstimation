# layouts

## Overview

Each module defines one format's keypoint enum and its `KeypointLayout`. Orders, skeletons and sigmas are copied
from mmpose's dataset configs and OpenPose's documentation, named in each layout's `reference`; tests compare them
against those sources.

## Components

| Component | Description |
| --------- | ----------- |
| [coco.py](coco.py) | `COCO_17`, `CocoKeypoint`. |
| [coco_wholebody.py](coco_wholebody.py) | `COCO_WHOLEBODY_133`, `WholeBodyKeypoint`: COCO body, feet, the Face-68 block and two Hand-21 blocks. |
| [halpe.py](halpe.py) | `HALPE_26`, `HalpeKeypoint`. |
| [mpii.py](mpii.py) | `MPII_16`, `MpiiKeypoint`. |
| [human36m.py](human36m.py) | `HUMAN36M_17`, `Human36mKeypoint`. |
| [openpose_body25.py](openpose_body25.py) | `OPENPOSE_BODY_25`, `Body25Keypoint`. |
| [hand.py](hand.py) | `HAND_21`, `HandKeypoint`, a standalone hand without sides. |
| [face.py](face.py) | `FACE_68`, `FaceKeypoint`, with contour edges defined here. |
