from __future__ import annotations

import torch

from .attention import MotionBertAttention
from .attention_axis import AttentionAxis
from .block_order import BlockOrder
from .mlp import MotionBertMlp


class MotionBertBlock(torch.nn.Module):
    """
    One layer block of the MotionBERT network: attention over joints and over frames.

    One DSTformer block, ported for inference from ``Block`` in ``lib/model/DSTformer.py`` of MotionBERT at commit
    705d3a9 (Apache-2.0) with ``st_mode`` ``stage_st`` or ``stage_ts``; dropout and stochastic depth, which are
    identities at inference, are left out. Parameter names match its checkpoints.

    Parameters
    ----------
    dim : int
        Feature width.
    num_heads : int
        Number of attention heads.
    mlp_ratio : float
        Hidden width of the perceptrons relative to ``dim``.
    order : BlockOrder
        Order of the spatial and temporal halves.
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, order: BlockOrder) -> None:
        super().__init__()
        self.order: BlockOrder = order
        hidden: int = int(dim * mlp_ratio)
        self.norm1_s: torch.nn.LayerNorm = torch.nn.LayerNorm(dim, eps=1e-6)
        self.norm1_t: torch.nn.LayerNorm = torch.nn.LayerNorm(dim, eps=1e-6)
        self.attn_s: MotionBertAttention = MotionBertAttention(dim, num_heads, AttentionAxis.SPATIAL)
        self.attn_t: MotionBertAttention = MotionBertAttention(dim, num_heads, AttentionAxis.TEMPORAL)
        self.norm2_s: torch.nn.LayerNorm = torch.nn.LayerNorm(dim, eps=1e-6)
        self.norm2_t: torch.nn.LayerNorm = torch.nn.LayerNorm(dim, eps=1e-6)
        self.mlp_s: MotionBertMlp = MotionBertMlp(dim, hidden, dim)
        self.mlp_t: MotionBertMlp = MotionBertMlp(dim, hidden, dim)

    def forward(self, x: torch.Tensor, frames: int) -> torch.Tensor:
        """
        Transform features.

        Parameters
        ----------
        x : torch.Tensor
            Features of shape (B T, J, C).
        frames : int
            Frames per sequence T.

        Returns
        -------
        torch.Tensor
            Features of the same shape.
        """
        match self.order:
            case BlockOrder.SPATIAL_TEMPORAL:
                x = self._spatial(x, frames)
                return self._temporal(x, frames)
            case BlockOrder.TEMPORAL_SPATIAL:
                x = self._temporal(x, frames)
                return self._spatial(x, frames)

    def _spatial(self, x: torch.Tensor, frames: int) -> torch.Tensor:
        attended: torch.Tensor = self.attn_s(self.norm1_s(x), frames)
        x = x + attended
        transformed: torch.Tensor = self.mlp_s(self.norm2_s(x))
        return x + transformed

    def _temporal(self, x: torch.Tensor, frames: int) -> torch.Tensor:
        attended: torch.Tensor = self.attn_t(self.norm1_t(x), frames)
        x = x + attended
        transformed: torch.Tensor = self.mlp_t(self.norm2_t(x))
        return x + transformed
