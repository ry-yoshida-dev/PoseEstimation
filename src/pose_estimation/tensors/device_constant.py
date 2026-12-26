from __future__ import annotations

import torch

from .host_upload import HostUpload


class DeviceConstant:
    """
    Keeps a constant of an estimator, such as the flip order of its keypoints, on the device after the first use.

    Building a constant such as a normalization mean or an index permutation with ``torch.tensor(..., device=cuda)``
    on every call makes the host wait for the device each time; the owner of a ``DeviceConstant`` uploads it on first
    use per device and dtype and then only looks it up.

    Parameters
    ----------
    values : tuple[float, ...]
        Values in row-major order.
    shape : tuple[int, ...]
        Shape of the tensor; its size must equal the number of values.

    Raises
    ------
    ValueError
        If ``shape`` does not hold the values.
    """

    def __init__(self, values: tuple[float, ...], shape: tuple[int, ...]) -> None:
        size: int = 1
        for length in shape:
            size *= length
        if size != len(values):
            raise ValueError(f"shape {shape} does not hold {len(values)} values.")
        self._values: tuple[float, ...] = values
        self._shape: tuple[int, ...] = shape
        self._tensors: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def on(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """
        Get the constant on a device.

        Parameters
        ----------
        device : torch.device
            Device of the result.
        dtype : torch.dtype
            Element type of the result.

        Returns
        -------
        torch.Tensor
            The constant, uploaded on the first request for this device and dtype.
        """
        key: tuple[torch.device, torch.dtype] = (device, dtype)
        tensor: torch.Tensor | None = self._tensors.get(key)
        if tensor is None:
            tensor = HostUpload.tensor(self._values, dtype, device).reshape(self._shape)
            self._tensors[key] = tensor
        return tensor
