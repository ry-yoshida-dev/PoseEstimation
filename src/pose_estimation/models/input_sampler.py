from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
from array_type import IndexArray
from data_scaler import FixedStandardizer
from image_container import ChannelOrder, HighBitDepth, ImageContainer, ImageInput, ImageSizes
from image_tools import CropRegions, LoadedImages, ResamplingCropper, SamplingLibrary
from inference_engine import HostUploader, widest_float_dtype
from PIL import Image


@dataclass(frozen=True, kw_only=True)
class InputSampler:
    """
    Makes the inputs of the top-down and bottom-up models: crops of images, with their channels in the model's order.

    Channels are normalized after they are ordered, for models that need it. ``sample`` cuts images that are loaded
    already; ``iter_inputs`` takes images of the host and loads only those the next inputs show.

    Attributes
    ----------
    cropper : ResamplingCropper
        Cuts the regions out of the images, in the input size of the model.
    channel_order : ChannelOrder
        Channel order the model takes, ``rgb`` or ``bgr``.
    normalization : FixedStandardizer | None
        Mean and standard deviation of each channel, in ``channel_order`` and on the 0-255 scale of 8-bit pixels; None
        for models taking the pixels as they are.

    Raises
    ------
    ValueError
        If the channel order is not RGB or BGR.
    """

    MAX_LOADED_PIXELS: ClassVar[int] = 2**25
    """
    Most pixels, padding included, ``iter_inputs`` loads at once, unless one image alone has more: 4 images of 4K or 16
    of Full HD, 100 MB in 8 bits.
    """
    _COLOR_ORDERS: ClassVar[frozenset[ChannelOrder]] = frozenset({ChannelOrder.RGB, ChannelOrder.BGR})

    cropper: ResamplingCropper
    channel_order: ChannelOrder
    normalization: FixedStandardizer | None

    def __post_init__(self) -> None:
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

    @staticmethod
    def sampling_library(chosen: SamplingLibrary | None, device: torch.device) -> SamplingLibrary:
        """
        Library that crops images of the host.

        Parameters
        ----------
        chosen : SamplingLibrary | None
            Library the settings name; None for the fastest on the device.
        device : torch.device
            Device of the model.

        Returns
        -------
        SamplingLibrary
            ``chosen``, or without one OpenCV for a model on the CPU and PyTorch for any other.
        """
        if chosen is not None:
            return chosen
        return SamplingLibrary.OPENCV if device.type == "cpu" else SamplingLibrary.TORCH

    @staticmethod
    def host_sizes(images: Sequence[ImageInput]) -> ImageSizes:
        """
        Sizes of images that are not loaded yet, checking that they can be.

        Parameters
        ----------
        images : Sequence[ImageInput]
            PIL images or image containers.

        Returns
        -------
        ImageSizes
            (width, height) of each image, shape (B, 2).

        Raises
        ------
        TypeError
            If an image is a bare array or anything else that does not name its channel order.
        ValueError
            If a PIL image has more than 8 bits per channel, which nobody told how to scale to 8 bits.
        """
        for index, image in enumerate(images):
            # Untyped callers pass arrays, whose shape would be taken for a size below.
            if not isinstance(image, Image.Image | ImageContainer):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise TypeError(  # pyright: ignore[reportUnreachable]
                    f"image {index} must be a PIL image or an image container, which names its channel order. "
                    + f"got {type(image).__name__}"
                )
            if isinstance(image, Image.Image) and HighBitDepth.is_high_bit_depth(image):
                raise ValueError(f"image {index} has more than 8 bits per channel (mode {image.mode}); scale it first.")
        return np.array([image.size for image in images], dtype=np.int64).reshape(-1, 2)

    @staticmethod
    def move_regions(regions: CropRegions, device: torch.device) -> CropRegions:
        """
        Move regions to the device of the model's outputs, in the widest floating-point type it computes in.

        Parameters
        ----------
        regions : CropRegions
            Regions on any device.
        device : torch.device
            Destination.

        Returns
        -------
        CropRegions
            The regions on ``device``.
        """
        dtype: torch.dtype = widest_float_dtype(device)
        return CropRegions(
            center=HostUploader.move(regions.center, device, dtype),
            scale=HostUploader.move(regions.scale, device, dtype),
        )

    def sample(
        self, images: LoadedImages, regions: CropRegions, image_indices: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        """
        Make one model input per region, from the image its index names.

        Parameters
        ----------
        images : LoadedImages
            The images.
        regions : CropRegions
            Regions, on the device of ``ResamplingCropper.region_sizes``.
        image_indices : torch.Tensor
            ``int64`` image of each region, shape (M,), on the device of the regions.
        device : torch.device
            Device of the model, on which images of an ``ImageBatch`` are already.

        Returns
        -------
        torch.Tensor
            ``float32`` inputs of shape (M, 3, input height, input width) on ``device``.

        Raises
        ------
        ValueError
            If the images are not RGB or BGR.
        """
        source_order: ChannelOrder = self.cropper.channel_order(images)
        self.check_channel_order(source_order)
        crops: torch.Tensor = self.cropper.crop(images, regions, image_indices, device)
        ordered: torch.Tensor = crops if source_order is self.channel_order else crops.flip(1)
        return ordered if self.normalization is None else self.normalization.transform(ordered, axis=1)

    def iter_inputs(
        self,
        images: Sequence[ImageInput],
        regions: CropRegions,
        image_indices: IndexArray,
        batch_size: int,
        device: torch.device,
    ) -> Iterator[torch.Tensor]:
        """
        Make the inputs of a model in mini-batches, loading images as the mini-batches need them.

        At most ``MAX_LOADED_PIXELS`` are loaded at once, whatever the number of images, and images without a region
        never. An image stays loaded while consecutive regions show it.

        Parameters
        ----------
        images : Sequence[ImageInput]
            PIL images or image containers of any sizes.
        regions : CropRegions
            Regions on the CPU.
        image_indices : IndexArray
            Non-decreasing position in ``images`` of the image of each region, shape (M,).
        batch_size : int
            Most inputs per mini-batch.
        device : torch.device
            Device of the model.

        Yields
        ------
        torch.Tensor
            ``float32`` inputs of the next regions, shape (at most ``batch_size``, 3, input height, input width), on
            ``device``.
        """
        sizes: ImageSizes = self.host_sizes(images)
        loaded: LoadedImages = []
        loaded_positions: IndexArray = np.empty(0, dtype=np.int64)
        for start in range(0, len(regions), batch_size):
            inputs: list[torch.Tensor] = []
            for rows in self._rows_loaded_together(sizes, image_indices, start, min(start + batch_size, len(regions))):
                positions, own_images = np.unique(image_indices[rows], return_inverse=True)
                if not np.array_equal(positions, loaded_positions):
                    loaded = self.cropper.load([images[int(position)] for position in positions], device)
                    loaded_positions = positions
                source: torch.device = ResamplingCropper.region_sizes(loaded).device
                inputs.append(
                    self.sample(
                        loaded,
                        self.move_regions(regions[rows], source),
                        HostUploader.tensor(own_images, torch.int64, source),
                        device,
                    )
                )
            yield inputs[0] if len(inputs) == 1 else torch.cat(inputs)

    @classmethod
    def _rows_loaded_together(
        cls, sizes: ImageSizes, image_indices: IndexArray, start: int, stop: int
    ) -> Iterator[slice]:
        """
        Divide the rows ``start:stop`` so that the images of each part, padded to one size, stay within the limit.
        """
        first: int = start
        count: int = 0
        width: int = 0
        height: int = 0
        for row in range(start, stop):
            if row > first and image_indices[row] == image_indices[row - 1]:
                continue
            own_width: int = sizes.item(int(image_indices[row]), 0)
            own_height: int = sizes.item(int(image_indices[row]), 1)
            padded_width: int = max(width, own_width)
            padded_height: int = max(height, own_height)
            if count and (count + 1) * padded_width * padded_height > cls.MAX_LOADED_PIXELS:
                yield slice(first, row)
                first, count, width, height = row, 1, own_width, own_height
            else:
                count, width, height = count + 1, padded_width, padded_height
        yield slice(first, stop)
