from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch
from data_scaler import FixedStandardizer
from image_container import ChannelOrder
from image_tools import CropRegions, LoadedImages, ResamplingCropper
from inference_engine import HostUploader, widest_float_dtype


@dataclass(frozen=True, kw_only=True)
class InputSampler:
    """
    Makes the inputs of the top-down and bottom-up models: crops of images, with their channels in the model's order.

    Channels are normalized after they are ordered, for models that need it.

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
