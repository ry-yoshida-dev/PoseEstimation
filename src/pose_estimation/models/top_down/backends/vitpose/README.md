# vitpose

## Overview

ViTPose returns one heatmap per keypoint: a small image, bright where the keypoint probably is. Decoding turns these heatmaps into keypoint coordinates. A heatmap is four times smaller than the crop, so its brightest pixel alone would be a coarse answer; DARK reads the position between the pixels from the slope and curvature around it. It smooths the heatmap first, because noise in the predicted values would falsify both. `dark_kernel_size: null` turns it off.

ViTPose and ViTPose++ checkpoints are loaded with transformers from safetensors and run with PyTorch, or exported once and run with ONNX Runtime or Triton.

## Components

| Component | Description |
| --------- | ----------- |
| [dark_refinement.py](dark_refinement.py) | `VitPoseDarkRefinement`: Moves ViTPose keypoints from the highest heatmap pixel to the peak between the pixels (DARK). |
| [expert.py](expert.py) | `VitPoseExpert`: Which dataset's keypoints a ViTPose++ checkpoint predicts. |
| [loader.py](loader.py) | `VitPoseLoader`: Opens ViTPose for `TopDownLoader`: a checkpoint run by PyTorch, or its export run by ONNX Runtime or Triton. |
| [network.py](network.py) | `VitPoseNetwork`: Runs ViTPose with transformers, from normalized person crops to one heatmap per keypoint. |
| [keypoint_decoder.py](keypoint_decoder.py) | `VitPoseKeypointDecoder`: Turns ViTPose's heatmaps, one per keypoint, into keypoint coordinates and confidences. |
| [export/](export/README.md) | Export of checkpoints for ONNX Runtime and Triton. |
| [parameters.py](parameters.py) | `VitPoseParameters`: Parameters of ViTPose and ViTPose++: the `parameters` section of `TopDownSettings` with `backend: vitpose`. |
