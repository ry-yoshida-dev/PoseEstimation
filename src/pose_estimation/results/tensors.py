from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from array_type import BoolArray, FloatArray
from geometry.planar import Boxes2D
from inference_engine import TensorRowGroups

from ..coordinates import ImageCoordinateSpace
from ..keypoints import KeypointLayout
from .arrays import PoseBatch


@dataclass(frozen=True, eq=False, kw_only=True)
class PoseTensors:
    """
    2D poses of the persons of many images on the device, as the tensor entry points of the estimators return them.

    This is ``PoseBatch`` for a GPU pipeline, such as a tracker running there. Whatever else a model says about each
    person is held next to these tensors with the same rows and follows by plain indexing, ``values[rows]``. Nothing
    here waits for the device except :meth:`to_batch`, which copies everything to the host.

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
    row_groups : TensorRowGroups
        Rows of each image, including images without persons: group ``i`` holds the persons of image ``i``.
    spaces : tuple[ImageCoordinateSpace, ...]
        Size and pixel convention of each image, known on the host, length B.
    boxes : Boxes2D[torch.Tensor] | None
        Person boxes of shape (N, 4), as they were given or detected; None when there are none.
    person_scores : torch.Tensor | None
        Per-person confidence, shape (N,); None when unknown.
    relative_depths : torch.Tensor | None
        Distance by which each keypoint lies behind the midpoint of the person's hips, seen from the camera, in meters,
        shape (N, K); None when the model estimates none.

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
    row_groups: TensorRowGroups
    spaces: tuple[ImageCoordinateSpace, ...]
    boxes: Boxes2D[torch.Tensor] | None = None
    person_scores: torch.Tensor | None = None
    relative_depths: torch.Tensor | None = None

    def __post_init__(self) -> None:
        count: int = len(self)
        keypoints: int = self.layout.size
        if self.coordinates.ndim != 3 or tuple(self.coordinates.shape[1:]) != (keypoints, 2):
            raise ValueError(f"coordinates must have shape (N, {keypoints}, 2). got {tuple(self.coordinates.shape)}")
        if not self.coordinates.is_floating_point() or not self.scores.is_floating_point():
            raise TypeError(f"coordinates and scores must be floating point. got {self.coordinates.dtype}")
        if tuple(self.scores.shape) != (count, keypoints) or tuple(self.is_valid.shape) != (count, keypoints):
            raise ValueError(f"scores and is_valid must have shape ({count}, {keypoints}).")
        if self.is_valid.dtype != torch.bool:
            raise TypeError(f"is_valid must be boolean. got {self.is_valid.dtype}")
        if (self.row_groups.group_count, self.row_groups.row_count) != (len(self.spaces), count):
            raise ValueError(
                f"row_groups must divide {count} persons among {len(self.spaces)} images. "
                + f"got {self.row_groups.row_count} among {self.row_groups.group_count}"
            )
        if self.boxes is not None and tuple(self.boxes.value.shape) != (count, 4):
            raise ValueError(f"boxes must have shape ({count}, 4). got {tuple(self.boxes.value.shape)}")
        if self.person_scores is not None and tuple(self.person_scores.shape) != (count,):
            raise ValueError(f"person_scores must have shape ({count},).")
        if self.relative_depths is not None and tuple(self.relative_depths.shape) != (count, keypoints):
            raise ValueError(f"relative_depths must have shape ({count}, {keypoints}).")
        devices: set[torch.device] = {self.scores.device, self.is_valid.device, self.row_groups.device}
        if self.boxes is not None:
            devices.add(self.boxes.value.device)
        if self.person_scores is not None:
            devices.add(self.person_scores.device)
        if self.relative_depths is not None:
            devices.add(self.relative_depths.device)
        if devices != {self.device}:
            raise ValueError(f"every tensor must be on {self.device}, the device of coordinates.")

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
        Position of each person's image in the batch.

        Returns
        -------
        torch.Tensor
            Non-decreasing ``int64`` image indices, shape (N,).
        """
        return self.row_groups.group_indices

    @property
    def has_relative_depths(self) -> bool:
        """
        Whether the poses come with relative depths, also when there is no person.

        Returns
        -------
        bool
            True if ``relative_depths`` is not None.
        """
        return self.relative_depths is not None

    def select(self, rows: torch.Tensor) -> PoseTensors:
        """
        Keep some persons without the host waiting; every image stays, possibly without persons.

        Parameters
        ----------
        rows : torch.Tensor
            ``int64`` rows to keep, ordered by image, such as the detections another step kept. ``row_groups.select``
            orders any rows by image.

        Returns
        -------
        PoseTensors
            Row ``i`` is row ``rows[i]`` of these poses.

        Raises
        ------
        TypeError
            If ``rows`` is a mask, whose rows ``mask.nonzero()`` finds, or neither ``int64`` nor ``int32``.
        ValueError
            If rows on the CPU are not ordered by image; on another device this is not checked and gives undefined
            groups.
        IndexError
            If a row on the CPU is negative or not below N; on another device this is not checked either.
        """
        # PyTorch takes ``uint8`` for a mask as well.
        if rows.dtype not in (torch.int64, torch.int32):
            raise TypeError(
                f"rows must be int64 row indices; mask.nonzero().squeeze(1) finds those of a mask. got {rows.dtype}"
            )
        if rows.device.type == "cpu" and bool(((rows < 0) | (rows >= len(self))).any()):
            raise IndexError(f"rows must be in [0, {len(self)}).")
        return replace(
            self,
            coordinates=self.coordinates[rows],
            scores=self.scores[rows],
            is_valid=self.is_valid[rows],
            row_groups=TensorRowGroups.from_group_indices(self.image_indices[rows], len(self.spaces)),
            boxes=None if self.boxes is None else self.boxes[rows],
            person_scores=None if self.person_scores is None else self.person_scores[rows],
            relative_depths=None if self.relative_depths is None else self.relative_depths[rows],
        )

    def to_batch(self) -> PoseBatch[ImageCoordinateSpace]:
        """
        Copy the poses to the host; the first copy waits for the device, the others find the work done.

        Returns
        -------
        PoseBatch[ImageCoordinateSpace]
            The same rows as ``float64`` arrays sharing no memory with the tensors, with NaN coordinates and depths
            and zero scores where keypoints are not valid.
        """
        valid: BoolArray = self.is_valid.detach().to("cpu", copy=True).numpy()
        return PoseBatch(
            layout=self.layout,
            coordinates=np.where(valid[:, :, np.newaxis], self._to_host(self.coordinates), np.nan),
            scores=np.where(valid, self._to_host(self.scores), 0.0),
            is_valid=valid,
            person_scores=None if self.person_scores is None else self._to_host(self.person_scores),
            boxes=None if self.boxes is None else Boxes2D(self._to_host(self.boxes.value), self.boxes.box_format),
            relative_depths=None
            if self.relative_depths is None
            else np.where(valid, self._to_host(self.relative_depths), np.nan),
            row_groups=self.row_groups.to_row_groups(),
            spaces=self.spaces,
        )

    @staticmethod
    def _to_host(values: torch.Tensor) -> FloatArray:
        # Values are widened on the host: devices such as MPS have no float64.
        return values.detach().to("cpu", copy=True).to(torch.float64).numpy()
