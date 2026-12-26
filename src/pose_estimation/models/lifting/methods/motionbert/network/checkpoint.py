from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

import torch


class MotionBertCheckpoint:
    """
    Reads the network weights out of MotionBERT training checkpoints (``best_epoch.bin``).

    The checkpoints are pickles; ModelDownloader scans catalog checkpoints before they reach here, and they are
    unpickled with ``weights_only=True``, which admits tensors and plain containers only.
    """

    KEY: str = "model_pos"
    PREFIX: str = "module."

    @classmethod
    def state(cls, path: Path) -> dict[str, torch.Tensor]:
        """
        Read the model state, without the ``module.`` prefix ``DataParallel`` saved it with.

        Parameters
        ----------
        path : Path
            Checkpoint file.

        Returns
        -------
        dict[str, torch.Tensor]
            Parameters by name.

        Raises
        ------
        KeyError
            If the checkpoint has no ``model_pos`` state.
        TypeError
            If the checkpoint or its state is not a mapping of tensors.
        """
        checkpoint: object = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, Mapping):
            raise TypeError(f"{path} must hold a mapping. got {type(checkpoint).__name__}")
        entries: Mapping[object, object] = cast(Mapping[object, object], checkpoint)
        if cls.KEY not in entries:
            raise KeyError(f"{path} has no {cls.KEY!r} state.")
        state: object = entries[cls.KEY]
        if not isinstance(state, Mapping):
            raise TypeError(f"{cls.KEY} must be a mapping. got {type(state).__name__}")
        tensors: dict[str, torch.Tensor] = {}
        name: object
        value: object
        for name, value in cast(Mapping[object, object], state).items():
            if not isinstance(name, str) or not isinstance(value, torch.Tensor):
                raise TypeError(f"{cls.KEY} must map names to tensors. got {type(value).__name__} for {name!r}")
            tensors[name.removeprefix(cls.PREFIX)] = value
        return tensors
