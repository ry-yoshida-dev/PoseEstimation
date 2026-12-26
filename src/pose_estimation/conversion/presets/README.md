# presets

## Overview

Conversions between the standard layouts, one module per source and target.

## Components

| Component | Description |
| --------- | ----------- |
| [coco_to_human36m.py](coco_to_human36m.py) | `COCO_TO_HUMAN36M`, as mmpose prepares 2D input for 3D lifters; neck base and head top are approximate. |
| [coco_to_body25.py](coco_to_body25.py) | `COCO_TO_BODY25`, with neck and mid-hip as midpoints and the feet missing. |
| [body25_to_coco.py](body25_to_coco.py) | `BODY25_TO_COCO`. |
| [halpe_to_coco.py](halpe_to_coco.py) | `HALPE_TO_COCO`. |
| [halpe_to_body25.py](halpe_to_body25.py) | `HALPE_TO_BODY25`, complete including the feet. |
| [wholebody_to_coco.py](wholebody_to_coco.py) | `WHOLEBODY_TO_COCO`. |
| [wholebody_to_body25.py](wholebody_to_body25.py) | `WHOLEBODY_TO_BODY25`, complete including the feet. |
| [wholebody_to_hand.py](wholebody_to_hand.py) | `WHOLEBODY_TO_LEFT_HAND` and `WHOLEBODY_TO_RIGHT_HAND`, to Hand-21. |
| [wholebody_to_face.py](wholebody_to_face.py) | `WHOLEBODY_TO_FACE`, to Face-68. |
