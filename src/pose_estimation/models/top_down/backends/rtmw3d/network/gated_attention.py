from __future__ import annotations

import math
from typing import ClassVar

import torch

from .scale_norm import ScaleNorm


class GatedAttention(torch.nn.Module):
    """
    Lets the keypoints of a person inform one another, so RTMW3D places hidden ones by those it sees.

    The gated attention unit of mmpose's ``RTMCCBlock`` with self-attention, without relative bias and rotary encoding.
    Dropout, an identity at inference, is left out.

    Parameters
    ----------
    width : int
        Features per keypoint.
    """

    ATTENTION_WIDTH: ClassVar[int] = 128
    EXPANSION: ClassVar[int] = 2

    def __init__(self, width: int) -> None:
        super().__init__()
        self.expanded_width: int = width * self.EXPANSION
        self.ln: ScaleNorm = ScaleNorm(width)
        self.uv: torch.nn.Linear = torch.nn.Linear(width, 2 * self.expanded_width + self.ATTENTION_WIDTH, bias=False)
        self.o: torch.nn.Linear = torch.nn.Linear(self.expanded_width, width, bias=False)
        self.gamma: torch.nn.Parameter = torch.nn.Parameter(torch.ones(2, self.ATTENTION_WIDTH))
        self.beta: torch.nn.Parameter = torch.nn.Parameter(torch.zeros(2, self.ATTENTION_WIDTH))
        self.res_scale: torch.nn.ParameterDict = torch.nn.ParameterDict({"scale": torch.ones(width)})

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Relate the keypoints.

        Parameters
        ----------
        features : torch.Tensor
            Features of shape (N, K, width).

        Returns
        -------
        torch.Tensor
            Features of the same shape.
        """
        projected: torch.Tensor = torch.nn.functional.silu(self.uv(self.ln(features)))
        gates: torch.Tensor = projected[:, :, : self.expanded_width]
        values: torch.Tensor = projected[:, :, self.expanded_width : 2 * self.expanded_width]
        base: torch.Tensor = projected[:, :, 2 * self.expanded_width :]
        queries: torch.Tensor = base * self.gamma[0] + self.beta[0]
        keys: torch.Tensor = base * self.gamma[1] + self.beta[1]
        affinities: torch.Tensor = torch.bmm(queries, keys.transpose(1, 2)) / math.sqrt(self.ATTENTION_WIDTH)
        attended: torch.Tensor = self.o(gates * torch.bmm(affinities.relu().square(), values))
        mixed: torch.Tensor = features * self.res_scale["scale"] + attended
        return mixed
