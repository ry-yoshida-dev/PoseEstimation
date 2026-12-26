# vitpose

## Overview

ViTPose returns one heatmap per keypoint: a small image, bright where the keypoint probably is. Decoding turns these heatmaps into keypoint coordinates. A heatmap is four times smaller than the crop, so its brightest pixel alone would be a coarse answer; DARK reads the position between the pixels from the slope and curvature around it. It smooths the heatmap first, because noise in the predicted values would falsify both.

ViTPose and ViTPose++ checkpoints are loaded with transformers from safetensors and run with PyTorch.

## Components

| Component | Description |
| --------- | ----------- |
| [parameter.py](parameter.py) | `VitPoseParameters`: Parameters of ViTPose and ViTPose++: the `parameters` section of `TopDownSettings` with `method: vitpose`. |
| [expert.py](expert.py) | `VitPoseExpert`: Which dataset's keypoints a ViTPose++ checkpoint predicts. |
| [graph.py](graph.py) | `VitPoseGraph`: Runs ViTPose with transformers, from normalized person crops to one heatmap per keypoint. |
| [keypoint_decoder.py](keypoint_decoder.py) | `HeatmapKeypointDecoder`: Turns ViTPose's heatmaps, one per keypoint, into keypoint coordinates and confidences. |
| [heatmap_refinement.py](heatmap_refinement.py) | `HeatmapRefinement`: Whether ViTPose keypoints are located between heatmap pixels or at the highest one. |
| [dark_refinement.py](dark_refinement.py) | `DarkRefinement`: Moves ViTPose keypoints from the highest heatmap pixel to the peak between the pixels (DARK). |
