# rtmpose

## Overview

RTMPose returns two rows of scores per keypoint, one for the columns and one for the rows of the crop at half-pixel steps (SimCC). Decoding turns them into keypoint coordinates by taking the best column and the best row.

RTMW and DWPose are built on RTMPose and share everything here: OpenMMLab's ONNX graphs, run with ONNX Runtime or Triton.

## Components

| Component | Description |
| --------- | ----------- |
| [parameter.py](parameter.py) | `RtmPoseParameters`: Parameters of RTMPose and the models built on it, RTMW and DWPose. |
| [keypoint_decoder.py](keypoint_decoder.py) | `SimccKeypointDecoder`: Turns the column and row scores RTMPose, RTMW and DWPose return (SimCC) into keypoint coordinates. |
| [simcc_score_rule.py](simcc_score_rule.py) | `SimccScoreRule`: How the confidence of an RTMPose keypoint follows from its best column score and its best row score. |
