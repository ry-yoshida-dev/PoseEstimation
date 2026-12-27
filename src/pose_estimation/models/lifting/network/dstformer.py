from __future__ import annotations

from collections import OrderedDict
from typing import ClassVar

import torch

from ..architecture import MotionBertArchitecture
from .block import MotionBertBlock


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
    architecture : MotionBertArchitecture
        Sizes of the network, those of the checkpoint it loads.
    """

    INPUT_NAME: ClassVar[str] = "motion"
    OUTPUT_NAME: ClassVar[str] = "pose3d"
    INPUT_CHANNELS: ClassVar[int] = 3
    """x, y and confidence of each joint."""
    OUTPUT_CHANNELS: ClassVar[int] = 3
    """x, y and z of each joint."""
    JOINT_COUNT: ClassVar[int] = 17

    def __init__(self, architecture: MotionBertArchitecture) -> None:
        super().__init__()
        width: int = architecture.dim_feat
        depth: int = architecture.depth
        self.joints_embed: torch.nn.Linear = torch.nn.Linear(self.INPUT_CHANNELS, width)
        self.blocks_st: torch.nn.ModuleList = torch.nn.ModuleList(
            MotionBertBlock(width, architecture.num_heads, architecture.mlp_ratio, is_spatial_first=True)
            for _ in range(depth)
        )
        self.blocks_ts: torch.nn.ModuleList = torch.nn.ModuleList(
            MotionBertBlock(width, architecture.num_heads, architecture.mlp_ratio, is_spatial_first=False)
            for _ in range(depth)
        )
        self.norm: torch.nn.LayerNorm = torch.nn.LayerNorm(width, eps=1e-6)
        self.pre_logits: torch.nn.Sequential = torch.nn.Sequential(
            OrderedDict([("fc", torch.nn.Linear(width, architecture.dim_rep)), ("act", torch.nn.Tanh())])
        )
        self.head: torch.nn.Linear = torch.nn.Linear(architecture.dim_rep, self.OUTPUT_CHANNELS)
        self.temp_embed: torch.nn.Parameter = torch.nn.Parameter(torch.zeros(1, architecture.max_length, 1, width))
        self.pos_embed: torch.nn.Parameter = torch.nn.Parameter(torch.zeros(1, self.JOINT_COUNT, width))
        self.ts_attn: torch.nn.ModuleList = torch.nn.ModuleList(torch.nn.Linear(width * 2, 2) for _ in range(depth))
        self.max_length: int = architecture.max_length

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
