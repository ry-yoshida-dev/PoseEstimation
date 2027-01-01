from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from array_type import BoolArray, FloatArray
from array_utility import RowGroups, create_read_only_view
from geometry.planar import Box2DFormat, Boxes2D
from inference_engine import HostUploader, TensorRowGroups

from ...coordinates import ImageCoordinateSpace
from ...results.tensors import PoseTensors


@dataclass(frozen=True, eq=False)
class CropPlacement:
    """
    Where crops the caller cut out come from, for the top-down estimator to return keypoints in image pixels.

    Each crop has an affine map from its pixel coordinates to its image's, both with integer coordinates at pixel
    centers, the convention of every decoder here. :meth:`from_slices` builds the maps of crops sliced out of images
    and optionally resized; any other placement, such as a rotated crop, is given as matrices.

    Attributes
    ----------
    crop_to_image : FloatArray
        Maps ``[[a, b, tx], [c, d, ty]]`` with ``x = a u + b v + tx``, ``y = c u + d v + ty``, shape (N, 2, 3).
    row_groups : RowGroups
        Crops of each image: group ``b`` holds the crops of image ``b``.
    image_sizes : FloatArray
        (width, height) of each image, shape (B, 2).

    Raises
    ------
    ValueError
        If shapes disagree, the maps are not finite, or ``row_groups`` does not divide the crops among the images.
    """

    crop_to_image: FloatArray
    row_groups: RowGroups
    image_sizes: FloatArray

    def __post_init__(self) -> None:
        count: int = int(self.crop_to_image.shape[0])
        if self.crop_to_image.shape != (count, 2, 3) or not np.all(np.isfinite(self.crop_to_image)):
            raise ValueError(f"crop_to_image must hold finite (N, 2, 3) maps. got {self.crop_to_image.shape}")
        if (
            self.image_sizes.ndim != 2
            or self.image_sizes.shape[1] != 2
            or not np.all(np.isfinite(self.image_sizes) & (self.image_sizes > 0))
        ):
            raise ValueError(f"image_sizes must be positive and finite of shape (B, 2). got {self.image_sizes.shape}")
        expected: tuple[int, int] = (int(self.image_sizes.shape[0]), count)
        if (self.row_groups.group_count, self.row_groups.row_count) != expected:
            raise ValueError(
                f"row_groups must divide {count} crops among {expected[0]} images. "
                + f"got {self.row_groups.row_count} among {self.row_groups.group_count}"
            )
        for name in ("crop_to_image", "image_sizes"):
            object.__setattr__(self, name, create_read_only_view(getattr(self, name)))

    @classmethod
    def from_slices(
        cls,
        regions: Boxes2D[FloatArray],
        crop_sizes: FloatArray,
        row_groups: RowGroups,
        image_sizes: FloatArray,
    ) -> CropPlacement:
        """
        Placement of crops sliced out of images, ``image[y1:y2, x1:x2]``, and possibly resized.

        A crop of width ``w`` resized from columns ``x1`` to ``x2`` maps crop pixel ``u`` to image pixel
        ``x1 + (u + 0.5) (x2 - x1) / w - 0.5``, the half-pixel-center mapping of OpenCV's and Pillow's resizing; an
        unresized crop maps ``u`` to ``x1 + u``.

        Parameters
        ----------
        regions : Boxes2D[FloatArray]
            Sliced regions of any format, given by the edges of the pixel block (``x2``, ``y2`` exclusive).
        crop_sizes : FloatArray
            (width, height) of each crop as given to the estimator, shape (N, 2).
        row_groups : RowGroups
            Crops of each image, in the order of ``regions``.
        image_sizes : FloatArray
            (width, height) of each image, shape (B, 2).

        Returns
        -------
        CropPlacement
            The placement.

        Raises
        ------
        ValueError
            If ``crop_sizes`` does not have one positive, finite size per region, or a region is empty, inverted or not
            finite, which no slice is.
        """
        corners: FloatArray = np.asarray(regions.to_format(Box2DFormat.XYXY), dtype=np.float64).reshape(-1, 4)
        sizes: FloatArray = np.asarray(crop_sizes, dtype=np.float64)
        if sizes.shape != (corners.shape[0], 2) or not np.all(np.isfinite(sizes) & (sizes > 0)):
            raise ValueError(
                f"crop_sizes must be positive and finite of shape ({corners.shape[0]}, 2). got {sizes.shape}"
            )
        is_filled: BoolArray = regions.is_valid()
        if not np.all(is_filled):
            raise ValueError(f"regions must be finite and not empty. got rows {np.flatnonzero(~is_filled).tolist()}")
        factors: FloatArray = (corners[:, 2:] - corners[:, :2]) / sizes
        offsets: FloatArray = corners[:, :2] + 0.5 * factors - 0.5
        matrices: FloatArray = np.zeros((corners.shape[0], 2, 3), dtype=np.float64)
        matrices[:, 0, 0] = factors[:, 0]
        matrices[:, 1, 1] = factors[:, 1]
        matrices[:, :, 2] = offsets
        return cls(
            crop_to_image=matrices,
            row_groups=row_groups,
            image_sizes=np.asarray(image_sizes, dtype=np.float64),
        )

    def __len__(self) -> int:
        return int(self.crop_to_image.shape[0])

    def apply(self, poses: PoseTensors) -> PoseTensors:
        """
        Map poses from crop pixels to the images the crops came from, on their device.

        Parameters
        ----------
        poses : PoseTensors
            One pose per crop, in crop pixels.

        Returns
        -------
        PoseTensors
            The same rows in image pixels, with XYXY boxes around the crops.
        """
        device: torch.device = poses.device
        dtype: torch.dtype = poses.coordinates.dtype
        matrices: torch.Tensor = HostUploader.tensor(self.crop_to_image, dtype, device)
        linear: torch.Tensor = matrices[:, :, :2]
        boxes: Boxes2D[torch.Tensor] | None = None
        if poses.boxes is not None:
            # The maps take pixel centers; box edges lie half a pixel further out in both spaces, so an edge maps by
            # A e + t + (1/2, 1/2) - A (1/2, 1/2): for a slice, x1 + u f rather than x1 + (u + 1/2) f - 1/2.
            edge_translation: torch.Tensor = matrices[:, :, 2] + 0.5 - linear.sum(dim=2) * 0.5
            x1, y1, x2, y2 = poses.boxes.to_format(Box2DFormat.XYXY).to(dtype).unbind(dim=1)
            corners: torch.Tensor = torch.stack((x1, y1, x2, y1, x2, y2, x1, y2), dim=1).reshape(-1, 4, 2)
            mapped: torch.Tensor = torch.einsum("nij,nkj->nki", linear, corners) + edge_translation[:, None, :]
            boxes = Boxes2D(torch.cat((mapped.amin(dim=1), mapped.amax(dim=1)), dim=1), Box2DFormat.XYXY)
        return replace(
            poses,
            coordinates=torch.einsum("nij,nkj->nki", linear, poses.coordinates) + matrices[:, None, :, 2],
            row_groups=TensorRowGroups.from_row_groups(self.row_groups, device),
            spaces=ImageCoordinateSpace.of_sizes(self.image_sizes),
            boxes=boxes,
        )
