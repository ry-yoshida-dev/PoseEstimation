from __future__ import annotations

import torch


class CoordinateDtype:
    """
    Floating-point type of pixel coordinates and of the geometry computed from them.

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
