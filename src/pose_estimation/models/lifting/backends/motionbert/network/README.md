# network

## Overview

An inference port of MotionBERT's DSTformer (`lib/model/DSTformer.py` of https://github.com/Walter0807/MotionBERT at commit 705d3a9, Apache-2.0) with `att_fuse` and `LayerNorm(eps=1e-6)`. Parameter names match the released checkpoints, which load strictly; dropout and stochastic depth, identities at inference, are left out.

## Components

| Component | Description |
| --------- | ----------- |
| [attention_axis.py](attention_axis.py) | `AttentionAxis`: Whether a MotionBERT attention layer relates the joints of a frame or the frames of a joint. |
| [block_order.py](block_order.py) | `BlockOrder`: Whether a block of the MotionBERT network looks at joints or at frames first. |
| [dstformer.py](dstformer.py) | `DSTformer`: The MotionBERT network (DSTformer), which turns the 2D motion of a person into 3D joints. |
| [attention.py](attention.py) | `MotionBertAttention`: Attention layer of the MotionBERT network, relating the joints of a frame or the frames of a joint. |
| [block.py](block.py) | `MotionBertBlock`: One layer block of the MotionBERT network: attention over joints and over frames. |
| [checkpoint.py](checkpoint.py) | `MotionBertCheckpoint`: Reads the network weights out of MotionBERT training checkpoints (`best_epoch.bin`). |
| [mlp.py](mlp.py) | `MotionBertMlp`: Feed-forward layer after each attention layer of the MotionBERT network. |
