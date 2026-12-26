from typing import ClassVar

import numpy as np
from array_type import UInt8Array
from image_container import ChannelOrder
from PIL import Image

from .image_input import ImageInput


class RgbConversion:
    """
    Turns images of any 8-bit mode or channel order into (H, W, 3) RGB ``uint8`` arrays, the input of every estimator.
    """

    HIGH_BIT_DEPTH_MODES: ClassVar[frozenset[str]] = frozenset({"I", "F", "I;16", "I;16L", "I;16B", "I;16N"})
    ALPHA_MODES: ClassVar[frozenset[str]] = frozenset({"RGBA", "LA", "PA", "RGBa", "La"})
    BACKGROUND: ClassVar[tuple[int, int, int, int]] = (255, 255, 255, 255)

    @classmethod
    def to_array(cls, image: ImageInput) -> UInt8Array:
        """
        Convert an image to an RGB array, compositing transparency over white.

        Colors under fully transparent pixels are arbitrary, so they must not reach the model.

        Parameters
        ----------
        image : ImageInput
            PIL image of any 8-bit mode, or an ``image_container`` container, converted by its channel order.

        Returns
        -------
        UInt8Array
            C-contiguous array of shape (H, W, 3).

        Raises
        ------
        ValueError
            If the image has a high bit depth, which PIL would clip instead of scale.
        """
        if not isinstance(image, Image.Image):
            return np.ascontiguousarray(image.to_array(ChannelOrder.RGB), dtype=np.uint8)
        if image.mode in cls.HIGH_BIT_DEPTH_MODES:
            raise ValueError(f"high-bit-depth images are not supported; scale them to 8 bits. got mode {image.mode}")
        if image.mode in cls.ALPHA_MODES or "transparency" in image.info:
            rgba: Image.Image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", rgba.size, cls.BACKGROUND), rgba)
        rgb: Image.Image = image if image.mode == "RGB" else image.convert("RGB")
        # ``np.array`` takes PIL's pixels into a new writable buffer, as ``np.asarray`` would into a read-only one.
        return np.array(rgb, dtype=np.uint8, order="C")
