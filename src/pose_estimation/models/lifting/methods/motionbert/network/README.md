# network

## Overview

An inference port of MotionBERT's DSTformer (`lib/model/DSTformer.py` of https://github.com/Walter0807/MotionBERT at commit 705d3a9, Apache-2.0) with `att_fuse` and `LayerNorm(eps=1e-6)`. Parameter names match the released checkpoints, which load strictly; dropout and stochastic depth, identities at inference, are left out.

## Components

| Component | Description |
| --------- | ----------- |
| [dstformer.py](dstformer.py) | `DSTformer`: the dual-stream spatio-temporal transformer. |
| [block.py](block.py) | `MotionBertBlock`: one spatial-temporal or temporal-spatial block. |
| [attention.py](attention.py) | `MotionBertAttention`: multi-head self-attention along joints or frames. |
| [mlp.py](mlp.py) | `MotionBertMlp`: the feed-forward layer of a block. |
| [attention_axis.py](attention_axis.py) | `AttentionAxis`: joints or frames. |
| [block_order.py](block_order.py) | `BlockOrder`: spatial first or temporal first. |
| [checkpoint.py](checkpoint.py) | `MotionBertCheckpoint`: the `model_pos` state of a training checkpoint, read with `weights_only=True`. |
