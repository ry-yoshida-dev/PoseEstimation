# rtmpose

## Overview

RTMPose returns two rows of scores per keypoint, one for the columns and one for the rows of the crop at half-pixel steps (SimCC). Decoding turns them into keypoint coordinates by taking the best column and the best row.

RTMW and DWPose are RTMPose models for whole-body keypoints, trained on other data, and differ only in their checkpoints. All use OpenMMLab's ONNX graphs, run with ONNX Runtime or Triton.

## Components

| Component | Description |
| --------- | ----------- |
| [keypoint_decoder.py](keypoint_decoder.py) | `RtmPoseKeypointDecoder`: Turns the column and row scores RTMPose, RTMW and DWPose return (SimCC) into keypoint coordinates. |
| [output.py](output.py) | `RtmPoseOutput`: The two outputs of an RTMPose graph, by their names in mmdeploy's ONNX exports, which its decoder reads. |
| [parameters.py](parameters.py) | `RtmPoseParameters`: Parameters of RTMPose and its checkpoints for whole bodies, RTMW and DWPose. |
| [score_rule.py](score_rule.py) | `RtmPoseScoreRule`: How the confidence of an RTMPose keypoint follows from its best column score and its best row score. |
