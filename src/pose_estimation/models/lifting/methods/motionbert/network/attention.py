from __future__ import annotations

import torch

from .attention_axis import AttentionAxis


class MotionBertAttention(torch.nn.Module):
    """
    Attention layer of the MotionBERT network, relating the joints of a frame or the frames of a joint.

    Multi-head self-attention of DSTformer along joints or frames, ported for inference from ``Attention`` in
    ``lib/model/DSTformer.py`` of https://github.com/Walter0807/MotionBERT at commit 705d3a9 (Apache-2.0), modes
    ``spatial`` and ``temporal``; parameter names match its checkpoints (``qkv``, ``proj``).

    Parameters
    ----------
    dim : int
        Feature width C.
    num_heads : int
        Number of heads; ``dim`` must be a multiple of it.
    axis : AttentionAxis
        Axis attended along.
    qkv_bias : bool
        Whether the query, key and value projection has a bias, True in DSTformer.

    Raises
    ------
    ValueError
        If ``dim`` is not a multiple of ``num_heads``.
    """

    def __init__(self, dim: int, num_heads: int, axis: AttentionAxis, qkv_bias: bool = True) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim must be a multiple of num_heads. got {dim} and {num_heads}")
        self.num_heads: int = num_heads
        self.scale: float = (dim // num_heads) ** -0.5
        self.axis: AttentionAxis = axis
        self.qkv: torch.nn.Linear = torch.nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj: torch.nn.Linear = torch.nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, frames: int) -> torch.Tensor:
        """
        Attend.

        Parameters
        ----------
        x : torch.Tensor
            Features of shape (B T, J, C), frames of each sequence consecutive.
        frames : int
            Frames per sequence T.

        Returns
        -------
        torch.Tensor
            Features of the same shape.
        """
        batch, joints, channels = x.shape
        head_dim: int = channels // self.num_heads
        qkv: torch.Tensor = self.qkv(x).reshape(batch, joints, 3, self.num_heads, head_dim).permute(2, 0, 3, 1, 4)
        query, key, value = qkv[0], qkv[1], qkv[2]
        match self.axis:
            case AttentionAxis.SPATIAL:
                attention: torch.Tensor = ((query @ key.transpose(-2, -1)) * self.scale).softmax(dim=-1)
                out: torch.Tensor = (attention @ value).transpose(1, 2).reshape(batch, joints, channels)
            case AttentionAxis.TEMPORAL:
                query_t, key_t, value_t = (
                    tensor.reshape(-1, frames, self.num_heads, joints, head_dim).permute(0, 2, 3, 1, 4)
                    for tensor in (query, key, value)
                )
                attention = ((query_t @ key_t.transpose(-2, -1)) * self.scale).softmax(dim=-1)
                out = (attention @ value_t).permute(0, 3, 2, 1, 4).reshape(batch, joints, channels)
        projected: torch.Tensor = self.proj(out)
        return projected
