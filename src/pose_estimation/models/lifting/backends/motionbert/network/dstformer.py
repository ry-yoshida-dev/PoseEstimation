from __future__ import annotations

from collections import OrderedDict
from typing import ClassVar

import torch

from .block import MotionBertBlock
from .block_order import BlockOrder


class DSTformer(torch.nn.Module):
    """
    The MotionBERT network (DSTformer), which turns the 2D motion of a person into 3D joints.

    MotionBERT's dual-stream spatio-temporal transformer (Zhu et al., ICCV 2023), ported for inference from
    ``DSTformer`` in ``lib/model/DSTformer.py`` of https://github.com/Walter0807/MotionBERT at commit 705d3a9
    (Apache-2.0), with ``att_fuse=True`` and the ``LayerNorm(eps=1e-6)`` of ``lib/utils/learning.py``
    ``load_backbone``. Parameter names match its checkpoints, so their ``model_pos`` state loads strictly once the
    ``module.`` prefix of ``DataParallel`` is removed. Weight initialization is left out: weights are always loaded.

    Parameters
    ----------
    dim_in : int
        Input channels per joint: x, y and confidence.
    dim_out : int
        Output channels per joint: x, y, z.
    dim_feat : int
        Feature width, 512 for MotionBERT and 256 for MotionBERT-Lite.
    dim_rep : int
        Width of the motion representation before the head, 512.
    depth : int
        Number of block pairs, 5.
    num_heads : int
        Attention heads, 8.
    mlp_ratio : float
        Hidden width of the perceptrons relative to ``dim_feat``: 2 for MotionBERT, 4 for MotionBERT-Lite.
    num_joints : int
        Joints per frame, 17.
    max_length : int
        Most frames per sequence, 243.
    """

    INPUT_NAME: ClassVar[str] = "motion"
    OUTPUT_NAME: ClassVar[str] = "pose3d"

    def __init__(
        self,
        dim_in: int = 3,
        dim_out: int = 3,
        dim_feat: int = 512,
        dim_rep: int = 512,
        depth: int = 5,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        num_joints: int = 17,
        max_length: int = 243,
    ) -> None:
        super().__init__()
        self.joints_embed: torch.nn.Linear = torch.nn.Linear(dim_in, dim_feat)
        self.blocks_st: torch.nn.ModuleList = torch.nn.ModuleList(
            MotionBertBlock(dim_feat, num_heads, mlp_ratio, BlockOrder.SPATIAL_TEMPORAL) for _ in range(depth)
        )
        self.blocks_ts: torch.nn.ModuleList = torch.nn.ModuleList(
            MotionBertBlock(dim_feat, num_heads, mlp_ratio, BlockOrder.TEMPORAL_SPATIAL) for _ in range(depth)
        )
        self.norm: torch.nn.LayerNorm = torch.nn.LayerNorm(dim_feat, eps=1e-6)
        self.pre_logits: torch.nn.Sequential = torch.nn.Sequential(
            OrderedDict([("fc", torch.nn.Linear(dim_feat, dim_rep)), ("act", torch.nn.Tanh())])
        )
        self.head: torch.nn.Linear = torch.nn.Linear(dim_rep, dim_out)
        self.temp_embed: torch.nn.Parameter = torch.nn.Parameter(torch.zeros(1, max_length, 1, dim_feat))
        self.pos_embed: torch.nn.Parameter = torch.nn.Parameter(torch.zeros(1, num_joints, dim_feat))
        self.ts_attn: torch.nn.ModuleList = torch.nn.ModuleList(torch.nn.Linear(dim_feat * 2, 2) for _ in range(depth))
        self.max_length: int = max_length

    def forward(self, motion: torch.Tensor) -> torch.Tensor:
        """
        Lift 2D motion to 3D.

        Parameters
        ----------
        motion : torch.Tensor
            Normalized 2D joints with confidence, shape (B, T, J, 3), T at most ``max_length``.

        Returns
        -------
        torch.Tensor
            3D joints of shape (B, T, J, 3).

        Raises
        ------
        ValueError
            If the sequences are longer than ``max_length``.
        """
        batch, frames, joints, channels = motion.shape
        if frames > self.max_length:
            raise ValueError(f"sequences must have at most {self.max_length} frames. got {frames}")
        features: torch.Tensor = self.joints_embed(motion.reshape(-1, joints, channels)) + self.pos_embed
        width: int = int(features.shape[-1])
        features = (features.reshape(batch, frames, joints, width) + self.temp_embed[:, :frames]).reshape(
            batch * frames, joints, width
        )
        for block_st, block_ts, fusion in zip(self.blocks_st, self.blocks_ts, self.ts_attn, strict=True):
            spatial_first: torch.Tensor = block_st(features, frames)
            temporal_first: torch.Tensor = block_ts(features, frames)
            alpha: torch.Tensor = fusion(torch.cat((spatial_first, temporal_first), dim=-1)).softmax(dim=-1)
            features = spatial_first * alpha[:, :, 0:1] + temporal_first * alpha[:, :, 1:2]
        representation: torch.Tensor = self.pre_logits(self.norm(features).reshape(batch, frames, joints, width))
        out: torch.Tensor = self.head(representation)
        return out
