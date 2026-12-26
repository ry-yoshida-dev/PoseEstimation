from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as functional

from ..tensors import HostUpload


class TorchCropper:
    """
    Device sampler of model inputs built on ``grid_sample``.

    Samples model inputs out of image tensors with one ``grid_sample`` call for every person of every image, on the
    device of the images.

    The images are placed in one zero canvas, each followed by a zero row and column, and the canvas is viewed as a
    single tall image, so one call samples crops of any number of images of any sizes; samples a full pixel or more
    outside their own image are masked, which reproduces a constant border exactly.

    Input pixel ``(x', y')`` is sampled at image pixel ``A @ (x', y', 1)`` with OpenCV's convention that integer
    coordinates are pixel centers, which ``align_corners=False`` expresses as ``(2 x + 1) / W - 1``. Bilinear
    interpolation with a zero border then equals ``cv2.warpAffine`` with ``INTER_LINEAR`` and a constant border, up to
    OpenCV's 1/32-pixel quantization of source positions; pixels outside the image take ``fill_value``, since sampling
    ``image - fill_value`` with a zero border and adding it back is the same as a constant border of that value.
    """

    @staticmethod
    def crop(
        images: torch.Tensor | Sequence[torch.Tensor],
        image_indices: torch.Tensor,
        input_to_image: torch.Tensor,
        input_width: int,
        input_height: int,
        fill_value: float = 0.0,
    ) -> torch.Tensor:
        """
        Sample one input per affine map, each from the image its index names.

        Parameters
        ----------
        images : torch.Tensor | Sequence[torch.Tensor]
            Images of shape (3, H, W) on the 0-255 scale, ``uint8`` or floating point, on one device; or one tensor of
            shape (B, 3, H, W).
        image_indices : torch.Tensor
            ``int64`` image of each input, shape (M,), on the device of the images.
        input_to_image : torch.Tensor
            Maps from input to image pixels, shape (M, 2, 3).
        input_width : int
            Input width in pixels.
        input_height : int
            Input height in pixels.
        fill_value : float
            Value of input pixels outside the image.

        Returns
        -------
        torch.Tensor
            ``float32`` inputs of shape (M, 3, input_height, input_width), rounded to integers when the images are
            ``uint8``, as OpenCV rounds its 8-bit output.

        Raises
        ------
        ValueError
            If there are no images, an image does not have three channels, or the images differ in dtype or device.
        """
        stack: Sequence[torch.Tensor] = list(images.unbind(0)) if isinstance(images, torch.Tensor) else images
        if not stack:
            raise ValueError("at least one image is needed.")
        device: torch.device = stack[0].device
        dtype: torch.dtype = stack[0].dtype
        if any(image.ndim != 3 or image.shape[0] != 3 for image in stack):
            raise ValueError(f"images must have shape (3, H, W). got {[tuple(image.shape) for image in stack]}")
        if any(image.device != device or image.dtype != dtype for image in stack):
            raise ValueError("images must share a dtype and a device.")
        count: int = int(input_to_image.shape[0])
        if count == 0:
            return torch.empty((0, 3, input_height, input_width), dtype=torch.float32, device=device)
        canvas, sizes = TorchCropper._canvas(images, stack, fill_value)
        image_count, _, slot_height, slot_width = canvas.shape
        tall: torch.Tensor = canvas.permute(1, 0, 2, 3).reshape(1, 3, image_count * slot_height, slot_width)
        matrices: torch.Tensor = input_to_image.to(device=device, dtype=torch.float32)
        xs: torch.Tensor = torch.arange(input_width, dtype=torch.float32, device=device)
        ys: torch.Tensor = torch.arange(input_height, dtype=torch.float32, device=device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        points: torch.Tensor = torch.stack((grid_x, grid_y, torch.ones_like(grid_x)), dim=-1)
        source: torch.Tensor = torch.einsum("mij,hwj->mhwi", matrices, points)
        own_sizes: torch.Tensor = sizes[image_indices][:, None, None, :]
        is_inside: torch.Tensor = ((source > -1.0) & (source < own_sizes)).all(dim=-1)
        row_offsets: torch.Tensor = (image_indices.to(torch.float32) * slot_height)[:, None, None]
        tall_x: torch.Tensor = (2.0 * source[..., 0] + 1.0) / slot_width - 1.0
        tall_y: torch.Tensor = (2.0 * (source[..., 1] + row_offsets) + 1.0) / (image_count * slot_height) - 1.0
        grid: torch.Tensor = torch.stack((tall_x, tall_y), dim=-1).reshape(1, count * input_height, input_width, 2)
        sampled: torch.Tensor = functional.grid_sample(
            tall, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        crops: torch.Tensor = sampled.reshape(3, count, input_height, input_width).permute(1, 0, 2, 3)
        crops = torch.where(is_inside[:, None], crops, 0.0) + fill_value
        if dtype == torch.uint8:
            crops = torch.round(crops).clamp(0.0, 255.0)
        return crops.contiguous()

    @staticmethod
    def _canvas(
        images: torch.Tensor | Sequence[torch.Tensor], stack: Sequence[torch.Tensor], fill_value: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device: torch.device = stack[0].device
        if isinstance(images, torch.Tensor):
            height, width = int(images.shape[2]), int(images.shape[3])
            canvas: torch.Tensor = functional.pad(images.float() - fill_value, (0, 1, 0, 1))
            sizes: torch.Tensor = torch.empty((len(stack), 2), dtype=torch.float32, device=device)
            sizes[:, 0] = float(width)
            sizes[:, 1] = float(height)
            return canvas, sizes
        max_height: int = max(int(image.shape[1]) for image in stack)
        max_width: int = max(int(image.shape[2]) for image in stack)
        canvas = torch.zeros((len(stack), 3, max_height + 1, max_width + 1), dtype=torch.float32, device=device)
        for slot, image in zip(canvas, stack, strict=True):
            slot[:, : image.shape[1], : image.shape[2]] = image.float() - fill_value
        extents: list[list[float]] = [[float(image.shape[2]), float(image.shape[1])] for image in stack]
        return canvas, HostUpload.tensor(extents, torch.float32, device)
