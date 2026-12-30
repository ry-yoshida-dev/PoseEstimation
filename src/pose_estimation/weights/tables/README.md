# tables

## Overview

The checkpoints of every pose model, which `POSE_WEIGHTS` collects, one table per source, pinned to the files read in December 2026. They stay together here instead of beside their models because only the catalog reads them, and it is used without loading any model code.

## Components

| Component | Description |
| --------- | ----------- |
| [openmmlab.py](openmmlab.py) | RTMPose, RTMW, DWPose and RTMO ONNX SDK zips and RTMW3D checkpoints of `download.openmmlab.com` (Apache-2.0). |
| [vitpose.py](vitpose.py) | ViTPose and ViTPose++ of `usyd-community` on the Hugging Face Hub (Apache-2.0, with the CC BY-NC 4.0 MAE pre-training). |
| [motionbert.py](motionbert.py) | MotionBERT checkpoints of `walterzhu/MotionBERT` on the Hugging Face Hub (Apache-2.0). |
