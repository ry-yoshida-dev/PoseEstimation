from __future__ import annotations

from collections.abc import Sequence

import torch
from array_type import FloatArray, IndexArray


class HostUpload:
    """
    Copies images, boxes and keypoints from the host to the device a pose model runs on.

    ``torch.tensor(values, device=cuda)`` and ``.to(cuda)`` copy from pageable memory and then synchronize the
    stream. On CUDA the values are staged in pinned memory instead and copied with ``non_blocking=True``; PyTorch's
    pinned allocator keeps the staging buffer alive until the copy has run. Every other copy waits: MPS reads the
    source while a non-blocking copy runs, so a caller overwriting it would corrupt the upload, and a non-blocking copy
    to the CPU could be read before its values arrive.
    """

    @staticmethod
    def tensor(
        values: Sequence[float] | Sequence[Sequence[float]] | FloatArray | IndexArray,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Copy host values to a device.

        Parameters
        ----------
        values : Sequence[float] | Sequence[Sequence[float]] | FloatArray | IndexArray
            Numbers, nested sequences of numbers or a NumPy array.
        dtype : torch.dtype
            Element type of the result.
        device : torch.device
            Destination.

        Returns
        -------
        torch.Tensor
            The values on ``device``.
        """
        # torch.tensor copies, so read-only arrays (the views immutable value types hand out) upload safely.
        host: torch.Tensor = torch.tensor(values, dtype=dtype)
        return HostUpload.move(host, device)

    @staticmethod
    def move(tensor: torch.Tensor, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
        """
        Move a tensor to a device, converting it on the source side when it comes from the host.

        Parameters
        ----------
        tensor : torch.Tensor
            Tensor on any device.
        device : torch.device
            Destination.
        dtype : torch.dtype | None, default=None
            Element type on the destination; None keeps the tensor's. Host tensors are converted before the
            transfer, so that types the destination lacks (float64 on MPS) never reach it.

        Returns
        -------
        torch.Tensor
            The tensor on ``device``; tensors already there with the requested type are returned as they are.
        """
        if dtype is not None and tensor.dtype != dtype and tensor.device.type == "cpu":
            tensor = tensor.to(dtype)
        if tensor.device != device:
            tensor = HostUpload._transfer(tensor, device)
        return tensor if dtype is None else tensor.to(dtype)

    @staticmethod
    def _transfer(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
        if device.type == "cuda" and tensor.device.type == "cpu":
            return tensor.pin_memory().to(device, non_blocking=True)
        return tensor.to(device)
