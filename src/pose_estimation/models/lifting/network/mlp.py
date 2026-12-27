from __future__ import annotations

import torch


class MotionBertMlp(torch.nn.Module):
    """
    Feed-forward layer after each attention layer of the MotionBERT network.

    Two-layer GELU perceptron of DSTformer blocks, ported for inference from ``MLP`` in ``lib/model/DSTformer.py`` of
    MotionBERT at commit 705d3a9 (Apache-2.0); parameter names match its checkpoints (``fc1``, ``fc2``).

    Parameters
    ----------
    dim : int
        Input and output width.
    hidden_dim : int
        Hidden width.
    """

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1: torch.nn.Linear = torch.nn.Linear(dim, hidden_dim)
        self.act: torch.nn.GELU = torch.nn.GELU()
        self.fc2: torch.nn.Linear = torch.nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Transform features.

        Parameters
        ----------
        x : torch.Tensor
            Features (..., dim).

        Returns
        -------
        torch.Tensor
            Features of the same shape.
        """
        out: torch.Tensor = self.fc2(self.act(self.fc1(x)))
        return out
