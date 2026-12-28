from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
from array_type import FloatArray, IndexArray, UInt8Array
from data_scaler import FixedStandardizer
from image_container import ArrayImageContainer, ChannelOrder, HighBitDepth, ImageBatch, ImageInput, ImageSizes
from inference_engine import HostUploader

from .alignment import InputAlignment
from .library import SamplingLibrary
from .regions import InputRegions
from .samplers import OpenCvSampler, TorchSampler

type LoadedImages = ImageBatch | list[UInt8Array]
"""Images ready to be sampled: a batch on the model's device, or RGB arrays of shape (H, W, 3) on the host."""


@dataclass(frozen=True, kw_only=True)
class InputSampler:
    """
    Makes the inputs of the top-down and bottom-up models: regions cut out of images, with their channels in its order.

    Channels are normalized after they are ordered, for models that need it.

    Images given to the NumPy API are sampled by ``library``: ``OPENCV`` warps them on the host, from regions computed
    on the CPU, and uploads only the inputs; ``TORCH`` uploads the images and samples them on the device. Images given
    as an ``ImageBatch`` are always sampled on their device.

    Attributes
    ----------
    input_width : int
        Model input width in pixels.
    input_height : int
        Model input height in pixels.
    channel_order : ChannelOrder
        Channel order the model takes, ``rgb`` or ``bgr``.
    normalization : FixedStandardizer | None
        Mean and standard deviation of each channel, in ``channel_order`` and on the 0-255 scale of 8-bit pixels; None
        for models taking the pixels as they are.
    alignment : InputAlignment
        How input pixels align with the regions.
    library : SamplingLibrary
        Library sampling the images given to the NumPy API.
    fill_value : float
        Value of input pixels outside the image, before normalization.

    Raises
    ------
    ValueError
        If a size is not positive or the channel order is not RGB or BGR.
    """

    _COLOR_ORDERS: ClassVar[frozenset[ChannelOrder]] = frozenset({ChannelOrder.RGB, ChannelOrder.BGR})

    input_width: int
    input_height: int
    channel_order: ChannelOrder
    normalization: FixedStandardizer | None
    alignment: InputAlignment
    library: SamplingLibrary
    fill_value: float = 0.0

    def __post_init__(self) -> None:
        if self.input_width <= 0 or self.input_height <= 0:
            raise ValueError(f"the input size must be positive. got {self.input_width}x{self.input_height}")
        self.check_channel_order(self.channel_order)

    @classmethod
    def check_channel_order(cls, channel_order: ChannelOrder) -> None:
        """
        Refuse channel orders that are not one of color pixels as models take them.

        Parameters
        ----------
        channel_order : ChannelOrder
            Channel order of images or of a model.

        Raises
        ------
        ValueError
            If the channel order is not RGB or BGR.
        """
        if channel_order not in cls._COLOR_ORDERS:
            raise ValueError(f"the channel order must be rgb or bgr. got {channel_order.value}")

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
            ``float32`` inputs of shape (M, 3, input_height, input_width) on ``device``.

        Raises
        ------
        ValueError
            If the images are not RGB or BGR.
        """
        width, height = self.input_width, self.input_height
        if isinstance(images, ImageBatch):
            self.check_channel_order(images.channel_order)
            matrices: torch.Tensor = regions.input_to_image(width, height, self.alignment)
            crops: torch.Tensor = TorchSampler.sample(images, image_indices, matrices, width, height, self.fill_value)
            return self._to_inputs(crops, images.channel_order)
        inverses: FloatArray = regions.image_to_input(width, height, self.alignment).double().numpy()
        indices: IndexArray = image_indices.numpy()
        warped: UInt8Array = OpenCvSampler.sample(images, indices, inverses, width, height, self.fill_value)
        uploaded: torch.Tensor = HostUploader.move(torch.from_numpy(warped), device).permute(0, 3, 1, 2)
        return self._to_inputs(uploaded, ChannelOrder.RGB)

    def _to_inputs(self, pixels: torch.Tensor, source_order: ChannelOrder) -> torch.Tensor:
        ordered: torch.Tensor = (pixels if source_order is self.channel_order else pixels.flip(1)).float()
        return ordered if self.normalization is None else self.normalization.transform(ordered, axis=1)
