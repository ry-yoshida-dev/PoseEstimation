from __future__ import annotations

from dataclasses import dataclass

import torch
from geometry.planar import Box2dConverter, Box2DFormat

from .alignment import InputAlignment


@dataclass(frozen=True, eq=False)
class InputRegions:
    """
    Which part of an image a model input shows: a person for top-down, the whole image for bottom-up estimators.

    A region is its ``center`` and ``scale``, the width and height in image pixels that the model input covers, as
    mmpose and transformers describe top-down crops. Every geometric step of top-down and one-stage estimation is
    computed here once, on the device and in the floating-point type of the tensors, for the NumPy and the tensor
    APIs alike.

    Attributes
    ----------
    center : torch.Tensor
        Region centers (x, y) in image pixels, shape (N, 2).
    scale : torch.Tensor
        Region sizes (width, height) in image pixels, shape (N, 2).

    Raises
    ------
    ValueError
        If the tensors do not have shape (N, 2) or differ in shape, dtype or device.
    """

    center: torch.Tensor
    scale: torch.Tensor

    def __post_init__(self) -> None:
        if self.center.ndim != 2 or self.center.shape[1] != 2 or self.center.shape != self.scale.shape:
            raise ValueError(f"center and scale must share a shape (N, 2). got {self.center.shape}, {self.scale.shape}")
        if self.center.dtype != self.scale.dtype or self.center.device != self.scale.device:
            raise ValueError("center and scale must share a dtype and a device.")

    @classmethod
    def around_boxes(
        cls, center: torch.Tensor, size: torch.Tensor, padding: float, input_width: int, input_height: int
    ) -> InputRegions:
        """
        Regions around person boxes, enlarged and widened or heightened to the input's aspect ratio.

        This is mmpose's ``GetBBoxCenterScale`` followed by ``TopdownAffine._fix_aspect_ratio``, and transformers'
        ``box_to_center_and_scale`` without its division by ``normalize_factor`` (200), which its warp undoes: the size
        is multiplied by ``padding``, then the shorter side relative to ``input_width / input_height`` is extended.
        mmpose pads before fixing the aspect ratio and transformers after, which gives the same region.

        Parameters
        ----------
        center : torch.Tensor
            Box centers (x, y), shape (N, 2).
        size : torch.Tensor
            Box sizes (width, height), shape (N, 2).
        padding : float
            Factor enlarging each box, 1.25 for every model here (mmpose ``GetBBoxCenterScale(padding=1.25)``,
            transformers ``padding_factor=1.25``).
        input_width : int
            Model input width in pixels.
        input_height : int
            Model input height in pixels.

        Returns
        -------
        InputRegions
            One region per box.
        """
        aspect_ratio: float = input_width / input_height
        padded: torch.Tensor = size * padding
        width: torch.Tensor = padded[:, 0]
        height: torch.Tensor = padded[:, 1]
        is_wide: torch.Tensor = width > height * aspect_ratio
        scale: torch.Tensor = torch.stack(
            (torch.where(is_wide, width, height * aspect_ratio), torch.where(is_wide, width / aspect_ratio, height)),
            dim=1,
        )
        return cls(center=center, scale=scale)

    @classmethod
    def from_boxes(
        cls, boxes: torch.Tensor, box_format: Box2DFormat, padding: float, input_width: int, input_height: int
    ) -> InputRegions:
        """
        Regions around person boxes of any format, as :meth:`around_boxes` computes them.

        Parameters
        ----------
        boxes : torch.Tensor
            Floating-point boxes of shape (N, 4) in ``box_format``, on any device.
        box_format : Box2DFormat
            Layout of the four columns.
        padding : float
            Factor enlarging each box.
        input_width : int
            Model input width in pixels.
        input_height : int
            Model input height in pixels.

        Returns
        -------
        InputRegions
            One region per box, on the device and in the dtype of ``boxes``.

        Raises
        ------
        ValueError
            If ``boxes`` does not have shape (N, 4) or is not floating point.
        """
        if boxes.ndim != 2 or boxes.shape[1] != 4 or not boxes.is_floating_point():
            raise ValueError(f"boxes must be floating point of shape (N, 4). got {boxes.dtype} {tuple(boxes.shape)}")
        centered: torch.Tensor = Box2dConverter.convert(boxes, box_format, Box2DFormat.UVWH)
        return cls.around_boxes(centered[:, :2], centered[:, 2:], padding, input_width, input_height)

    @classmethod
    def letterbox(
        cls, image_sizes: torch.Tensor, input_width: int, input_height: int, size_factor: int = 32
    ) -> InputRegions:
        """
        Regions mapping whole images into an input of fixed size, scaled to fit and centered on a padded border.

        This is mmpose's ``BottomupResize`` with ``resize_mode='fit'`` and ``use_udp=False``, the test pipeline of RTMO
        and of its mmdeploy SDK export: the image is scaled by ``min(W / w, H / h)`` and its center placed at the
        input's center.

        Parameters
        ----------
        image_sizes : torch.Tensor
            Floating-point (width, height) of each image, shape (N, 2).
        input_width : int
            Model input width in pixels, a multiple of ``size_factor``.
        input_height : int
            Model input height in pixels, a multiple of ``size_factor``.
        size_factor : int
            Multiple the input size must be, 32 in mmpose.

        Returns
        -------
        InputRegions
            One region per image, covering the image and the padding around it.

        Raises
        ------
        ValueError
            If the input size is not a multiple of ``size_factor``, as ``BottomupResize`` requires in fit mode.
        """
        if input_width % size_factor or input_height % size_factor:
            raise ValueError(f"the input size must be a multiple of {size_factor}. got {input_width}x{input_height}")
        image_width: torch.Tensor = image_sizes[:, 0]
        image_height: torch.Tensor = image_sizes[:, 1]
        ratio: torch.Tensor = image_width / image_height
        resized_width: torch.Tensor = torch.clamp(input_height * ratio, max=float(input_width))
        resized_height: torch.Tensor = torch.clamp(input_width / ratio, max=float(input_height))
        scale: torch.Tensor = torch.stack(
            (image_width * input_width / resized_width, image_height * input_height / resized_height), dim=1
        )
        return cls(center=image_sizes * 0.5, scale=scale)

    def __len__(self) -> int:
        return int(self.center.shape[0])

    def input_to_image(self, input_width: int, input_height: int, alignment: InputAlignment) -> torch.Tensor:
        """
        Affine maps from model input pixels to image pixels.

        Parameters
        ----------
        input_width : int
            Model input width in pixels.
        input_height : int
            Model input height in pixels.
        alignment : InputAlignment
            How input pixels align with the region.

        Returns
        -------
        torch.Tensor
            Matrices of shape (N, 2, 3), each ``[[sx, 0, tx], [0, sy, ty]]`` with ``x = sx * x' + tx``.
        """
        factor_x: torch.Tensor = self.scale[:, 0] / alignment.pixel_span(input_width)
        factor_y: torch.Tensor = self.scale[:, 1] / alignment.pixel_span(input_height)
        offsets: torch.Tensor = self.center - self.scale * 0.5
        zeros: torch.Tensor = torch.zeros_like(factor_x)
        rows_x: torch.Tensor = torch.stack((factor_x, zeros, offsets[:, 0]), dim=1)
        rows_y: torch.Tensor = torch.stack((zeros, factor_y, offsets[:, 1]), dim=1)
        return torch.stack((rows_x, rows_y), dim=1)

    def image_to_input(self, input_width: int, input_height: int, alignment: InputAlignment) -> torch.Tensor:
        """
        Affine maps from image pixels to model input pixels, the matrices ``cv2.warpAffine`` takes.

        Parameters
        ----------
        input_width : int
            Model input width in pixels.
        input_height : int
            Model input height in pixels.
        alignment : InputAlignment
            How input pixels align with the region.

        Returns
        -------
        torch.Tensor
            Matrices of shape (N, 2, 3), the inverses of :meth:`input_to_image`.
        """
        forward: torch.Tensor = self.input_to_image(input_width, input_height, alignment)
        factor_x: torch.Tensor = forward[:, 0, 0]
        factor_y: torch.Tensor = forward[:, 1, 1]
        zeros: torch.Tensor = torch.zeros_like(factor_x)
        rows_x: torch.Tensor = torch.stack((1.0 / factor_x, zeros, -forward[:, 0, 2] / factor_x), dim=1)
        rows_y: torch.Tensor = torch.stack((zeros, 1.0 / factor_y, -forward[:, 1, 2] / factor_y), dim=1)
        return torch.stack((rows_x, rows_y), dim=1)

    def to_image(self, fractions: torch.Tensor) -> torch.Tensor:
        """
        Map points given as fractions of the regions to image pixels.

        Decoders return keypoints as fractions of the region: ``x' / W`` for SimCC (mmpose ``SimCCLabel.decode``
        followed by ``TopdownPoseEstimator.add_pred_to_datasample``) and ``x_heatmap / (W_heatmap - 1)`` for unbiased
        heatmaps (transformers ``transform_preds``, mmpose ``UDPHeatmap.decode``). Both references then compute
        ``fraction * scale + center - scale / 2``, as this does.

        Parameters
        ----------
        fractions : torch.Tensor
            Points of shape (N, K, 2), each region's points relative to its top-left corner and size.

        Returns
        -------
        torch.Tensor
            Image pixel coordinates of shape (N, K, 2), in the dtype of the regions.
        """
        scale: torch.Tensor = self.scale[:, None, :]
        return fractions.to(self.scale.dtype) * scale + self.center[:, None, :] - scale * 0.5

    def boxes_to_image(self, boxes: torch.Tensor, input_width: int, input_height: int) -> torch.Tensor:
        """
        Map corner boxes from model input pixels to image pixels, as mmpose's ``BottomupPoseEstimator`` does.

        Parameters
        ----------
        boxes : torch.Tensor
            Boxes of shape (N, M, 4) as x1, y1, x2, y2 in input pixels, M per region.
        input_width : int
            Model input width in pixels.
        input_height : int
            Model input height in pixels.

        Returns
        -------
        torch.Tensor
            Boxes of shape (N, M, 4) in image pixels.
        """
        corners: torch.Tensor = boxes.to(self.scale.dtype).reshape(boxes.shape[0], -1, 2)
        fractions: torch.Tensor = torch.stack((corners[..., 0] / input_width, corners[..., 1] / input_height), dim=-1)
        return self.to_image(fractions).reshape(boxes.shape)

    def points_to_image(self, points: torch.Tensor, input_width: int, input_height: int) -> torch.Tensor:
        """
        Map points from model input pixels to image pixels, as mmpose's ``BottomupPoseEstimator`` maps keypoints.

        Parameters
        ----------
        points : torch.Tensor
            Points of shape (N, K, 2) in input pixels, K per region.
        input_width : int
            Model input width in pixels.
        input_height : int
            Model input height in pixels.

        Returns
        -------
        torch.Tensor
            Points of shape (N, K, 2) in image pixels, in the dtype of the regions.
        """
        values: torch.Tensor = points.to(self.scale.dtype)
        return self.to_image(torch.stack((values[..., 0] / input_width, values[..., 1] / input_height), dim=-1))

    @classmethod
    def letterbox_uniform(
        cls,
        count: int,
        image_width: int,
        image_height: int,
        input_width: int,
        input_height: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> InputRegions:
        """
        Letterbox regions of ``count`` images of one size, built on the device from Python numbers.

        Parameters
        ----------
        count : int
            Number of images.
        image_width : int
            Width of every image.
        image_height : int
            Height of every image.
        input_width : int
            Model input width in pixels.
        input_height : int
            Model input height in pixels.
        dtype : torch.dtype
            Floating-point type of the regions.
        device : torch.device
            Device of the regions.

        Returns
        -------
        InputRegions
            The regions :meth:`letterbox` computes for these sizes.
        """
        sizes: torch.Tensor = torch.empty((count, 2), dtype=dtype, device=device)
        sizes[:, 0] = float(image_width)
        sizes[:, 1] = float(image_height)
        return cls.letterbox(sizes, input_width, input_height)
