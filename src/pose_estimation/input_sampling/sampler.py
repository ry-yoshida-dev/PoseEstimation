from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from array_type import FloatArray, IndexArray, UInt8Array
from image_container import ArrayImageContainer, ChannelOrder, HighBitDepth, ImageBatch, ImageInput, ImageSizes
from inference_engine import HostUpload

from .alignment import InputAlignment
from .library import SamplingLibrary
from .pixel_normalization import PixelNormalization
from .regions import InputRegions
from .samplers import OpenCvSampler, TorchSampler

type LoadedImages = ImageBatch | list[UInt8Array]
"""Images ready to be sampled: a batch on the model's device, or RGB arrays of shape (H, W, 3) on the host."""


class InputSampler:
    """
    Makes the inputs of the top-down and bottom-up models: cuts regions out of images and normalizes their pixels.

    Images given to the NumPy API are sampled by ``library``: ``OPENCV`` warps them on the host, from regions computed
    on the CPU, and uploads only the inputs; ``TORCH`` uploads the images and samples them on the device. Images given
    as an ``ImageBatch`` are always sampled on their device.

    Parameters
    ----------
    input_width : int
        Model input width in pixels.
    input_height : int
        Model input height in pixels.
    normalization : PixelNormalization
        Mean, standard deviation and channel order of the inputs.
    alignment : InputAlignment
        How input pixels align with the regions.
    library : SamplingLibrary
        Library sampling the images given to the NumPy API.
    fill_value : float
        Value of input pixels outside the image, before normalization.

    Raises
    ------
    ValueError
        If a size is not positive.
    """

    def __init__(
        self,
        input_width: int,
        input_height: int,
        normalization: PixelNormalization,
        alignment: InputAlignment,
        library: SamplingLibrary,
        fill_value: float = 0.0,
    ) -> None:
        if input_width <= 0 or input_height <= 0:
            raise ValueError(f"the input size must be positive. got {input_width}x{input_height}")
        self.input_width: int = input_width
        self.input_height: int = input_height
        self.normalization: PixelNormalization = normalization
        self.alignment: InputAlignment = alignment
        self.library: SamplingLibrary = library
        self.fill_value: float = fill_value

    def load(self, images: Sequence[ImageInput], device: torch.device) -> LoadedImages:
        """
        Convert images of the NumPy API to 8-bit RGB where ``library`` samples them.

        Parameters
        ----------
        images : Sequence[ImageInput]
            PIL images of any 8-bit mode, transparent ones composited over white, or image containers of any channel
            order.
        device : torch.device
            Device the model runs on.

        Returns
        -------
        LoadedImages
            An ``ImageBatch`` on ``device`` for ``TORCH``, host arrays for ``OPENCV``.

        Raises
        ------
        ValueError
            If a PIL image has a high bit depth, which nobody told how to scale to 8 bits.
        """
        match self.library:
            case SamplingLibrary.TORCH:
                return ImageBatch.from_inputs(images, device=device, high_bit_depth=HighBitDepth.RAISE)
            case SamplingLibrary.OPENCV:
                return [
                    ArrayImageContainer.from_input(
                        image, channel_order=ChannelOrder.RGB, high_bit_depth=HighBitDepth.RAISE
                    ).value
                    for image in images
                ]

    @staticmethod
    def host_sizes(images: LoadedImages) -> ImageSizes:
        """
        Sizes of the images on the host.

        Parameters
        ----------
        images : LoadedImages
            The images.

        Returns
        -------
        ImageSizes
            (width, height) of each image, shape (B, 2).
        """
        if isinstance(images, ImageBatch):
            return images.sizes
        return np.array([(image.shape[1], image.shape[0]) for image in images], dtype=np.int64).reshape(-1, 2)

    @staticmethod
    def region_sizes(images: LoadedImages) -> torch.Tensor:
        """
        Sizes of the images on the device their regions are computed on: that of a batch, the CPU for host arrays.

        Parameters
        ----------
        images : LoadedImages
            The images.

        Returns
        -------
        torch.Tensor
            ``int64`` (width, height) of each image, shape (B, 2).
        """
        if isinstance(images, ImageBatch):
            return images.device_sizes
        return torch.from_numpy(InputSampler.host_sizes(images))

    def sample(
        self, images: LoadedImages, regions: InputRegions, image_indices: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        """
        Make one model input per region, from the image its index names.

        Parameters
        ----------
        images : LoadedImages
            The images.
        regions : InputRegions
            Regions, on the device of :meth:`region_sizes`.
        image_indices : torch.Tensor
            ``int64`` image of each region, shape (M,), on the device of the regions.
        device : torch.device
            Device the inputs are returned on.

        Returns
        -------
        torch.Tensor
            Normalized inputs of shape (M, 3, input_height, input_width) on ``device``.
        """
        width, height = self.input_width, self.input_height
        if isinstance(images, ImageBatch):
            matrices: torch.Tensor = regions.input_to_image(width, height, self.alignment)
            crops: torch.Tensor = TorchSampler.sample(images, image_indices, matrices, width, height, self.fill_value)
            return self.normalization.apply(crops, images.channel_order)
        inverses: FloatArray = regions.image_to_input(width, height, self.alignment).double().numpy()
        indices: IndexArray = image_indices.numpy()
        warped: UInt8Array = OpenCvSampler.sample(images, indices, inverses, width, height, self.fill_value)
        uploaded: torch.Tensor = HostUpload.move(torch.from_numpy(warped), device).permute(0, 3, 1, 2)
        return self.normalization.apply(uploaded, ChannelOrder.RGB)
