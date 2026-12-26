from __future__ import annotations

import torch


class CoordinateDtype:
    """
    Precision keypoint coordinates are computed in on a device: double, except on Apple GPUs, which lack it.

    Coordinates are ``float64``, as the NumPy references compute them, except on Apple MPS devices, which have no
    ``float64``.
    """

    @staticmethod
    def of(device: torch.device) -> torch.dtype:
        """
        Choose the coordinate type of a device.

        Parameters
        ----------
        device : torch.device
            Device the coordinates are computed on.

        Returns
        -------
        torch.dtype
            ``float32`` on MPS, ``float64`` elsewhere.
        """
        return torch.float32 if device.type == "mps" else torch.float64
