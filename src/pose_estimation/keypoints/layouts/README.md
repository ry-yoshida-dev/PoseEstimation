# layouts

## Overview

Each module defines one format's keypoint enum and its `KeypointLayout`. Orders and skeletons are copied
from mmpose's dataset configs and OpenPose's documentation, named in each layout's `reference`; tests compare them
against those sources.

## Components

| Component | Description |
| --------- | ----------- |
| [coco.py](coco.py) | `COCO_17`, `CocoKeypoint`: the 17 body keypoints ViTPose, RTMPose and RTMO return. |
| [coco_wholebody.py](coco_wholebody.py) | `COCO_WHOLEBODY_133`, `WholeBodyKeypoint`: the body, feet, face and hands RTMW and DWPose return. |
| [halpe.py](halpe.py) | `HALPE_26`, `HalpeKeypoint`: the body with feet the Halpe-26 models of RTMPose return. |
| [mpii.py](mpii.py) | `MPII_16`, `MpiiKeypoint`: the body keypoints the MPII expert of ViTPose++ returns. |
| [human36m.py](human36m.py) | `HUMAN36M_17`, `Human36mKeypoint`: the joints the MotionBERT lifter takes and returns. |
| [openpose_body25.py](openpose_body25.py) | `OPENPOSE_BODY_25`, `Body25Keypoint`: the body with feet of OpenPose, for exchanging poses with tools that expect it; no model here returns it. |
| [hand.py](hand.py) | `HAND_21`, `HandKeypoint`: the landmarks the hand model of RTMPose returns, for one hand without a side. |
| [face.py](face.py) | `FACE_68`, `FaceKeypoint`: the facial landmarks of whole-body poses on their own. |
