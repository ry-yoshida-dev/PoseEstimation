from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from array_type import FloatArray, IndexArray, UInt8Array


class OpenCvCropper:
    """
    Host sampler of model inputs built on OpenCV.

    Samples model inputs out of 8-bit images on the host with ``cv2.warpAffine``, as mmpose's ``TopdownAffine``,
    ``BottomupResize`` and rtmlib's ``top_down_affine`` do, one call per input.
    """

    @staticmethod
    def crop(
        images: Sequence[UInt8Array],
        image_indices: IndexArray,
        image_to_input: FloatArray,
        input_width: int,
        input_height: int,
        fill_value: float = 0.0,
    ) -> UInt8Array:
        """
        Sample one input per affine map, each from the image its index names.

        Parameters
        ----------
        images : Sequence[UInt8Array]
            Images of shape (H, W, 3).
        image_indices : IndexArray
            Image of each input, shape (M,).
        image_to_input : FloatArray
            Maps from image to input pixels, shape (M, 2, 3).
        input_width : int
            Input width in pixels.
        input_height : int
            Input height in pixels.
        fill_value : float
            Value of input pixels outside the image: 0 for top-down crops (``cv2.warpAffine``'s default border), 114 for
            RTMO's letterbox (``BottomupResize(pad_val=(114, 114, 114))``).

        Returns
        -------
        UInt8Array
            Inputs of shape (M, input_height, input_width, 3), bilinearly interpolated (``cv2.INTER_LINEAR``).
        """
        import cv2

        crops: UInt8Array = np.empty((image_to_input.shape[0], input_height, input_width, 3), dtype=np.uint8)
        for index, (image_index, matrix) in enumerate(zip(image_indices, image_to_input, strict=True)):
            crops[index] = cv2.warpAffine(
                images[int(image_index)],
                np.asarray(matrix, dtype=np.float64),
                (input_width, input_height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(fill_value, fill_value, fill_value),
            )
        return crops
