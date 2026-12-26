# presets

## Overview

Conversions between the standard layouts, one module per source and target.

## Components

| Component | Description |
| --------- | ----------- |
| [coco_to_human36m.py](coco_to_human36m.py) | `COCO_TO_HUMAN36M`: prepares COCO poses for the 3D lifter, as mmpose does; neck base and head top are approximate. |
| [coco_to_body25.py](coco_to_body25.py) | `COCO_TO_BODY25`: COCO poses for tools expecting OpenPose; neck and mid-hip are midpoints, the feet are missing. |
| [body25_to_coco.py](body25_to_coco.py) | `BODY25_TO_COCO`: OpenPose poses for tools expecting COCO. |
| [halpe_to_coco.py](halpe_to_coco.py) | `HALPE_TO_COCO`: the COCO keypoints of RTMPose's Halpe-26 poses. |
| [halpe_to_body25.py](halpe_to_body25.py) | `HALPE_TO_BODY25`: RTMPose's Halpe-26 poses for tools expecting OpenPose, complete including the feet. |
| [wholebody_to_coco.py](wholebody_to_coco.py) | `WHOLEBODY_TO_COCO`: the COCO body keypoints of whole-body poses. |
| [wholebody_to_body25.py](wholebody_to_body25.py) | `WHOLEBODY_TO_BODY25`: whole-body poses for tools expecting OpenPose, complete including the feet. |
| [wholebody_to_hand.py](wholebody_to_hand.py) | `WHOLEBODY_TO_LEFT_HAND` and `WHOLEBODY_TO_RIGHT_HAND`: one hand of whole-body poses as a standalone hand. |
| [wholebody_to_face.py](wholebody_to_face.py) | `WHOLEBODY_TO_FACE`: the face of whole-body poses as standalone landmarks. |
