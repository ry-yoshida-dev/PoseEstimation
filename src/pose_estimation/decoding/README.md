# decoding

## Overview

Decoding of model outputs into keypoints in crop fractions, batched on the device: SimCC vectors (RTMPose, RTMW, DWPose) and heatmaps with a choice of DARK refinement (ViTPose). Every constant follows the cited implementation: mmpose @759b39c, rtmlib @5ea82df and transformers 5.x.

## Components

| Component | Description |
| --------- | ----------- |
| [keypoint_decoder.py](keypoint_decoder.py) | `KeypointDecoder`: the outputs it reads, unflipping, flip averaging and decoding. |
| [keypoint_decoders/](keypoint_decoders/README.md) | The SimCC and heatmap decoders. |
| [crop_keypoints.py](crop_keypoints.py) | `CropKeypoints`: decoded locations as fractions of the crop, scores and validity. |
| [simcc_score_rule.py](simcc_score_rule.py) | `SimccScoreRule`: minimum (mmpose) or mean (rtmlib) of the x and y maxima. |
| [heatmap_refinement.py](heatmap_refinement.py) | `HeatmapRefinement`: none, DARK of mmpose 1.x, DARK of mmpose 0.x and ViTPose (default), or DARK of transformers. |
| [gaussian_blur.py](gaussian_blur.py) | `GaussianBlur`: separable blur matching `cv2.GaussianBlur` and `scipy.ndimage.gaussian_filter`. |
| [blur_border.py](blur_border.py) | `BlurBorder`: reflect-101, symmetric or zero padding of the blur. |
| [taylor_refinement.py](taylor_refinement.py) | `TaylorRefinement`: the second-order Newton step of DARK on log heatmaps. |
