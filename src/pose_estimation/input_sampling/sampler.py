from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from array_type import FloatArray, IndexArray, UInt8Array

from ..tensors import HostUpload
from .alignment import InputAlignment
from .library import SamplingLibrary
from .opencv_sampler import OpenCvSampler
from .regions import InputRegions
from .torch_sampler import TorchSampler


class InputSampler:
    """
    Cuts the inputs of the top-down and bottom-up estimators out of images, on the host or on the device.

    Images given as NumPy arrays are sampled by ``sampler``: ``OPENCV`` warps them on the host, from regions computed
    on the CPU, and uploads only the inputs; ``TORCH`` samples images already uploaded to the device. Images given as
    tensors are always sampled on their device. The top-down and bottom-up estimators share this dispatch.

    Parameters
    ----------
    input_width : int
        Model input width in pixels.
    input_height : int
        Model input height in pixels.
    alignment : InputAlignment
        How input pixels align with the regions.
    sampler : SamplingLibrary
        Sampler of images given as NumPy arrays.
    fill_value : float
        Value of input pixels outside the image.

    Raises
    ------
    ValueError
        If a size is not positive.
    """

    def __init__(
        self,
        input_width: int,
        input_height: int,
        alignment: InputAlignment,
        sampler: SamplingLibrary,
        fill_value: float = 0.0,
    ) -> None:
        if input_width <= 0 or input_height <= 0:
            raise ValueError(f"the input size must be positive. got {input_width}x{input_height}")
        self.input_width: int = input_width
        self.input_height: int = input_height
        self.alignment: InputAlignment = alignment
        self.sampler: SamplingLibrary = sampler
        self.fill_value: float = fill_value

    @property
    def is_host_sampled(self) -> bool:
        """
        Whether images given as NumPy arrays are sampled on the host.

        Returns
        -------
        bool
            True for ``OPENCV``.
        """
        return self.sampler is SamplingLibrary.OPENCV

    def region_device(self, device: torch.device) -> torch.device:
        """
        Device the regions of images given as NumPy arrays are computed on.

        Parameters
        ----------
        device : torch.device
            Device the model runs on.

        Returns
        -------
        torch.device
            The CPU for host sampling, ``device`` otherwise.
        """
        return torch.device("cpu") if self.is_host_sampled else device

    def sample(
        self,
        regions: InputRegions,
        image_indices: torch.Tensor,
        device: torch.device,
        images: torch.Tensor | Sequence[torch.Tensor] | None = None,
        host_images: Sequence[UInt8Array] | None = None,
    ) -> torch.Tensor:
        """
        Sample one input per region from the image its index names.

        Parameters
        ----------
        regions : InputRegions
            Regions, on the CPU with ``host_images``, on the device of ``images`` otherwise.
        image_indices : torch.Tensor
            ``int64`` image of each region, shape (M,), on the device of the regions.
        device : torch.device
            Device the inputs are returned on.
        images : torch.Tensor | Sequence[torch.Tensor] | None
            Device images of shape (3, H, W), or one tensor (B, 3, H, W).
        host_images : Sequence[UInt8Array] | None
            Host images of shape (H, W, 3), sampled with OpenCV.

        Returns
        -------
        torch.Tensor
            Inputs of shape (M, 3, input_height, input_width) on ``device``, on the 0-255 scale.

        Raises
        ------
        ValueError
            If not exactly one of ``images`` and ``host_images`` is given.
        """
        if images is not None and host_images is not None:
            raise ValueError("exactly one of device and host images is needed.")
        width, height = self.input_width, self.input_height
        if host_images is not None:
            if len(regions) == 0:
                return torch.empty((0, 3, height, width), device=device)
            matrices: FloatArray = regions.image_to_input(width, height, self.alignment).double().numpy()
            indices: IndexArray = image_indices.numpy().astype(np.intp)
            crops: UInt8Array = OpenCvSampler.sample(host_images, indices, matrices, width, height, self.fill_value)
            return HostUpload.move(torch.from_numpy(crops), device).permute(0, 3, 1, 2)
        if images is None:
            raise ValueError("exactly one of device and host images is needed.")
        return TorchSampler.sample(
            images,
            image_indices,
            regions.input_to_image(width, height, self.alignment),
            width,
            height,
            self.fill_value,
        )
