from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar

import torch
from image_container import ChannelOrder
from inference_engine import DeviceConstant


@dataclass(frozen=True)
class PixelNormalization:
    """
    Normalizes the pixels an estimator gives its model the way the model was trained: ``(pixel - mean) / std``.

    Values are on the 0-255 scale of 8-bit pixels; ImageNet's ``mean=(0.485, 0.456, 0.406)`` and
    ``std=(0.229, 0.224, 0.225)`` of transformers processors are ``(123.675, 116.28, 103.53)`` and
    ``(58.395, 57.12, 57.375)`` here, which is how mmpose writes them.

    Attributes
    ----------
    mean : tuple[float, float, float]
        Value subtracted from each channel, in ``channel_order``.
    std : tuple[float, float, float]
        Divisor of each channel, in ``channel_order``.
    channel_order : ChannelOrder
        Channel order the model takes, ``rgb`` or ``bgr``.

    Raises
    ------
    ValueError
        If a value is not finite, a divisor is not positive, or the channel order is not RGB or BGR.
    """

    COLOR_ORDERS: ClassVar[frozenset[ChannelOrder]] = frozenset({ChannelOrder.RGB, ChannelOrder.BGR})

    mean: tuple[float, float, float] = (123.675, 116.28, 103.53)
    std: tuple[float, float, float] = (58.395, 57.12, 57.375)
    channel_order: ChannelOrder = ChannelOrder.RGB

    def __post_init__(self) -> None:
        if len(self.mean) != 3 or len(self.std) != 3:
            raise ValueError(f"mean and std need three channels. got {self.mean} and {self.std}")
        if not all(math.isfinite(value) for value in (*self.mean, *self.std)):
            raise ValueError(f"mean and std must be finite. got {self.mean} and {self.std}")
        if any(value <= 0.0 for value in self.std):
            raise ValueError(f"std must be positive. got {self.std}")
        if self.channel_order not in self.COLOR_ORDERS:
            raise ValueError(f"models take rgb or bgr inputs. got {self.channel_order.value}")

    def apply(self, pixels: torch.Tensor, source_order: ChannelOrder) -> torch.Tensor:
        """
        Reorder the channels of images into ``channel_order`` and normalize them.

        The host does not wait for the device: channels are reordered by a flip, and the mean and standard deviation
        are uploaded once per device and kept by this object.

        Parameters
        ----------
        pixels : torch.Tensor
            Images of shape (N, 3, H, W) on the 0-255 scale, of any dtype and device.
        source_order : ChannelOrder
            Channel order of ``pixels``, ``rgb`` or ``bgr``.

        Returns
        -------
        torch.Tensor
            ``float32`` images of shape (N, 3, H, W) on the device of ``pixels``.

        Raises
        ------
        ValueError
            If ``source_order`` is not RGB or BGR.
        """
        if source_order not in self.COLOR_ORDERS:
            raise ValueError(f"images must be rgb or bgr. got {source_order.value}")
        ordered: torch.Tensor = pixels.float() if source_order is self.channel_order else pixels.flip(1).float()
        device: torch.device = pixels.device
        return (ordered - self._mean.on(device, torch.float32)) * self._inverse_std.on(device, torch.float32)

    @cached_property
    def _mean(self) -> DeviceConstant:
        return DeviceConstant(self.mean, (1, 3, 1, 1))

    @cached_property
    def _inverse_std(self) -> DeviceConstant:
        return DeviceConstant(tuple(1.0 / value for value in self.std), (1, 3, 1, 1))
