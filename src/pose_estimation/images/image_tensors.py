from __future__ import annotations

from collections.abc import Sequence

import torch
from array_type import UInt8Array

from ..tensors import HostUpload
from .image_input import ImageInput
from .rgb_conversion import RgbConversion


class ImageTensors:
    """
    Uploads images to the model's device for the top-down and bottom-up estimators.

    Moves images given as PIL images, containers or arrays to a device as (3, H, W) ``uint8`` RGB tensors, the form the
    tensor APIs of the estimators take, copying 8-bit pixels only.
    """

    @staticmethod
    def from_arrays(arrays: Sequence[UInt8Array], device: torch.device) -> list[torch.Tensor]:
        """
        Upload (H, W, 3) arrays.

        Parameters
        ----------
        arrays : Sequence[UInt8Array]
            RGB images.
        device : torch.device
            Destination.

        Returns
        -------
        list[torch.Tensor]
            Channel-first views of the uploaded images.

        Notes
        -----
        On the CPU, tensors share the memory of writable arrays; read-only arrays are copied, since PyTorch has no
        read-only tensors. CUDA uploads go through pinned memory without making the host wait.
        """
        return [
            HostUpload.move(torch.from_numpy(array) if array.flags.writeable else torch.tensor(array), device).permute(
                2, 0, 1
            )
            for array in arrays
        ]

    @classmethod
    def from_inputs(cls, images: Sequence[ImageInput], device: torch.device) -> list[torch.Tensor]:
        """
        Convert images to RGB and upload them.

        Parameters
        ----------
        images : Sequence[ImageInput]
            PIL images or image containers.
        device : torch.device
            Destination.

        Returns
        -------
        list[torch.Tensor]
            (3, H, W) ``uint8`` RGB tensors.
        """
        return cls.from_arrays([RgbConversion.to_array(image) for image in images], device)
