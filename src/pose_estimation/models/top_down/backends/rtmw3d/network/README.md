# network

## Overview

The RTMW3D network: a CSPNeXt backbone computes feature maps of a crop, the neck mixes them, and the head scores the columns, rows and depths of every keypoint. Ported from [mmpose](https://github.com/open-mmlab/mmpose) at commit 759b39c (Apache-2.0) for inference; attribute names such as `gau` and `cls_x` are those of its checkpoints.

## Components

| Component | Description |
| --------- | ----------- |
| [network.py](network.py) | `Rtmw3dNetwork`: The whole network, from normalized crops to scores. |
| [backbone.py](backbone.py) | `CspNextBackbone`: Turns a crop into feature maps at strides 8, 16 and 32. |
| [neck.py](neck.py) | `CspNextNeck`: Exchanges detail and context between the three feature maps, for the head. |
| [head.py](head.py) | `Rtmw3dHead`: Turns the feature maps into the scores of every keypoint. |
| [cspnext_layer.py](cspnext_layer.py) | `CspNextLayer`: Layer of the backbone and the neck, in which half of the channels run through blocks. |
| [cspnext_block.py](cspnext_block.py) | `CspNextBlock`: Residual block of these layers. |
| [channel_attention.py](channel_attention.py) | `ChannelAttention`: Weights the channels of a feature map in the backbone. |
| [pyramid_pooling.py](pyramid_pooling.py) | `PyramidPooling`: Joins maxima over windows of several sizes in the last stage of the backbone. |
| [conv_block.py](conv_block.py) | `ConvBlock`: Convolution, batch normalization and activation. |
| [gated_attention.py](gated_attention.py) | `GatedAttention`: Lets the keypoints of a person inform one another in the head. |
| [scale_norm.py](scale_norm.py) | `ScaleNorm`: Scales feature vectors to one learned length in the head. |
