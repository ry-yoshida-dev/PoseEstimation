from __future__ import annotations

import torch


class MotionBertMlp(torch.nn.Module):
    """
    Feed-forward layer after each attention layer of the MotionBERT network.

    Two-layer GELU perceptron of DSTformer blocks, ported for inference from ``MLP`` in ``lib/model/DSTformer.py`` of
    MotionBERT at commit 705d3a9 (Apache-2.0); parameter names match its checkpoints (``fc1``, ``fc2``).

    Parameters
    ----------
    in_features : int
        Input width.
    hidden_features : int
        Hidden width.
    out_features : int
        Output width.
    """

    def __init__(self, in_features: int, hidden_features: int, out_features: int) -> None:
        super().__init__()
        self.fc1: torch.nn.Linear = torch.nn.Linear(in_features, hidden_features)
        self.act: torch.nn.GELU = torch.nn.GELU()
        self.fc2: torch.nn.Linear = torch.nn.Linear(hidden_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Transform features.

        Parameters
        ----------
        x : torch.Tensor
            Features (..., in_features).

        Returns
        -------
        torch.Tensor
            Features (..., out_features).
        """
        out: torch.Tensor = self.fc2(self.act(self.fc1(x)))
        return out
