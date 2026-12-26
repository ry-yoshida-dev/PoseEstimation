from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from array_type import BoolArray, FloatArray
from geometry.planar import Box2dConverter, Box2DFormat

from ..keypoints import KeypointLayout
from ..poses import PackedPoseBatch, PixelOrigin


@dataclass(frozen=True, eq=False)
class PoseTensors:
    """
    2D poses of several images on the device, as the tensor entry points of the estimators return them.

    The persons of all images are packed along one axis, as in ``PackedPoseBatch``.

    This is the device-resident counterpart of ``PackedPoseBatch``, returned by the tensor API of every estimator so
    that the poses of a GPU pipeline stay on the GPU, e.g. for a tracker or a 3D lifter running there. Persons of all
    images form one tensor, image after image; ``offsets`` marks where each image's persons start, on the device, so
    nothing here waits for it. :meth:`to_packed` copies everything to the host at once.

    Attributes
    ----------
    layout : KeypointLayout
        Keypoint layout of every pose.
    coordinates : torch.Tensor
        Floating-point pixel coordinates (x, y) in each person's image, shape (N, K, 2).
    scores : torch.Tensor
        Per-keypoint confidence, shape (N, K).
    is_valid : torch.Tensor
        Boolean, whether each keypoint was located, shape (N, K); other coordinates carry no meaning.
    offsets : torch.Tensor
        ``int64`` first rows of the images, shape (B + 1,), non-decreasing from 0 to N, on the device of
        ``coordinates``.
    image_sizes : tuple[tuple[int, int], ...]
        (width, height) of each image, known on the host.
    boxes : torch.Tensor | None
        Person boxes in ``box_format``, shape (N, 4); None when there are none.
    box_format : Box2DFormat
        Layout of the columns of ``boxes``.
    person_scores : torch.Tensor | None
        Per-person confidence, shape (N,); None when unknown.
    pixel_origin : PixelOrigin
        Where integer coordinates sit within a pixel.

    Raises
    ------
    ValueError
        If shapes or devices disagree. Values on the device are not inspected, which would make the host wait.
    TypeError
        If coordinates or scores are not floating point, or ``is_valid`` is not boolean.
    """

    layout: KeypointLayout
    coordinates: torch.Tensor
    scores: torch.Tensor
    is_valid: torch.Tensor
    offsets: torch.Tensor
    image_sizes: tuple[tuple[int, int], ...]
    boxes: torch.Tensor | None = None
    box_format: Box2DFormat = Box2DFormat.XYXY
    person_scores: torch.Tensor | None = None
    pixel_origin: PixelOrigin = PixelOrigin.PIXEL_CENTER

    def __post_init__(self) -> None:
        count: int = int(self.coordinates.shape[0])
        keypoints: int = self.layout.size
        if self.coordinates.ndim != 3 or tuple(self.coordinates.shape[1:]) != (keypoints, 2):
            raise ValueError(f"coordinates must have shape (N, {keypoints}, 2). got {tuple(self.coordinates.shape)}")
        if not self.coordinates.is_floating_point() or not self.scores.is_floating_point():
            raise TypeError(f"coordinates and scores must be floating point. got {self.coordinates.dtype}")
        if tuple(self.scores.shape) != (count, keypoints) or tuple(self.is_valid.shape) != (count, keypoints):
            raise ValueError(f"scores and is_valid must have shape ({count}, {keypoints}).")
        if self.is_valid.dtype != torch.bool:
            raise TypeError(f"is_valid must be boolean. got {self.is_valid.dtype}")
        if tuple(self.offsets.shape) != (len(self.image_sizes) + 1,) or self.offsets.dtype != torch.int64:
            raise ValueError(f"offsets must be int64 of shape ({len(self.image_sizes) + 1},).")
        if self.boxes is not None and tuple(self.boxes.shape) != (count, 4):
            raise ValueError(f"boxes must have shape ({count}, 4). got {tuple(self.boxes.shape)}")
        if self.person_scores is not None and tuple(self.person_scores.shape) != (count,):
            raise ValueError(f"person_scores must have shape ({count},).")
        tensors: tuple[torch.Tensor | None, ...] = (
            self.scores,
            self.is_valid,
            self.offsets,
            self.boxes,
            self.person_scores,
        )
        if any(tensor is not None and tensor.device != self.coordinates.device for tensor in tensors):
            raise ValueError("every tensor must be on the device of coordinates.")

    @staticmethod
    def offsets_of(image_indices: torch.Tensor, image_count: int) -> torch.Tensor:
        """
        Offsets of persons sorted by image, computed on their device without waiting for it.

        Parameters
        ----------
        image_indices : torch.Tensor
            Non-decreasing ``int64`` image of each person, shape (N,).
        image_count : int
            Number of images B.

        Returns
        -------
        torch.Tensor
            ``int64`` offsets of shape (B + 1,).
        """
        counts: torch.Tensor = torch.zeros(image_count, dtype=torch.int64, device=image_indices.device)
        counts.scatter_add_(0, image_indices, torch.ones_like(image_indices))
        return torch.cat((counts.new_zeros(1), torch.cumsum(counts, dim=0)))

    def __len__(self) -> int:
        return int(self.coordinates.shape[0])

    @property
    def device(self) -> torch.device:
        """
        Device the poses are on.

        Returns
        -------
        torch.device
            Device of ``coordinates``.
        """
        return self.coordinates.device

    @property
    def image_indices(self) -> torch.Tensor:
        """
        Image of each person, computed on the device.

        Returns
        -------
        torch.Tensor
            ``int64`` indices of shape (N,).
        """
        rows: torch.Tensor = torch.arange(len(self), dtype=torch.int64, device=self.device)
        return torch.searchsorted(self.offsets[1:], rows, right=True)

    def boxes_in(self, box_format: Box2DFormat) -> torch.Tensor | None:
        """
        Convert the person boxes to a format of choice on their device.

        Parameters
        ----------
        box_format : Box2DFormat
            Format to return.

        Returns
        -------
        torch.Tensor | None
            Boxes of shape (N, 4), or None when there are none.
        """
        return None if self.boxes is None else Box2dConverter.convert(self.boxes, self.box_format, box_format)

    def to_packed(self) -> PackedPoseBatch:
        """
        Copy the poses to the host; the first copy waits for the device, the others find the work done.

        Returns
        -------
        PackedPoseBatch
            The same persons, with NaN coordinates and zero scores where keypoints are not valid, and XYXY boxes.
        """
        xyxy: torch.Tensor | None = self.boxes_in(Box2DFormat.XYXY)
        # Values are widened on the host: devices such as MPS have no float64.
        valid: BoolArray = self.is_valid.detach().cpu().numpy()
        coordinates: FloatArray = self.coordinates.detach().cpu().to(torch.float64).numpy()
        scores: FloatArray = self.scores.detach().cpu().to(torch.float64).numpy()
        boxes: FloatArray | None = None if xyxy is None else xyxy.detach().cpu().to(torch.float64).numpy()
        person_scores: FloatArray | None = (
            None if self.person_scores is None else self.person_scores.detach().cpu().to(torch.float64).numpy()
        )
        return PackedPoseBatch(
            layout=self.layout,
            coordinates=np.where(valid[:, :, np.newaxis], coordinates, np.nan),
            scores=np.where(valid, scores, 0.0),
            is_valid=valid,
            offsets=self.offsets.detach().cpu().numpy().astype(np.intp),
            image_sizes=np.asarray(self.image_sizes, dtype=np.float64).reshape(-1, 2),
            boxes=boxes,
            person_scores=person_scores,
            pixel_origin=self.pixel_origin,
        )
