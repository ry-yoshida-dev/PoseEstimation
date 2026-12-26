# reference

## Overview

Code copied verbatim from the projects the estimators reproduce, so that tests compare the ports with the original pre- and post-processing instead of with hand-written expectations. Each file names its source repository, commit and license in its header; only imports are gathered or rewritten. All sources are Apache-2.0. The directory is excluded from ruff, mypy and basedpyright, and tests load it with `importlib` so that the untyped code stays out of the type checkers.

## Components

| Component | Source | Description |
| --------- | ------ | ----------- |
| [mmpose_post_processing.py](mmpose_post_processing.py) | [mmpose](https://github.com/open-mmlab/mmpose) @ 759b39c | SimCC and heatmap maxima, `gaussian_blur`, `refine_keypoints_dark_udp`, box center/scale, `get_warp_matrix`, `get_udp_warp_matrix`, `_fix_aspect_ratio`, `flip_heatmaps`, `flip_vectors`. |
| [rtmlib_post_processing.py](rtmlib_post_processing.py) | [rtmlib](https://github.com/Tau-J/rtmlib) @ 5ea82df | `post_dark_udp` (mmpose 0.x, as the ViTPose repository evaluates), SimCC maxima with mean scores, `bbox_xyxy2cs`, `get_warp_matrix`, `top_down_affine`. |
| [transformers_vitpose.py](transformers_vitpose.py) | [transformers](https://github.com/huggingface/transformers) 5.27.1 | `get_keypoint_predictions` and `post_dark_unbiased_data_processing` of the ViTPose image processor, whose module imports torchvision. |
| [motionbert_dstformer.py](motionbert_dstformer.py) | [MotionBERT](https://github.com/Walter0807/MotionBERT) @ 705d3a9 | `lib/model/DSTformer.py`. |
| [motionbert_drop.py](motionbert_drop.py) | [MotionBERT](https://github.com/Walter0807/MotionBERT) @ 705d3a9 | `lib/model/drop.py`, imported by the DSTformer copy. |
| [motionbert_data.py](motionbert_data.py) | [MotionBERT](https://github.com/Walter0807/MotionBERT) @ 705d3a9 | `crop_scale`, `flip_data` and the pixel normalization of `read_input`. |
