from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray, IndexArray
from geometry.planar import Box2DFormat, Boxes2D

from ..read_only_array import ReadOnlyArray


@dataclass(frozen=True, eq=False)
class CropPlacement:
    """
    Placement of caller-cut crops in their original images.

    Where person crops a caller cut out came from, so that keypoints found in the crops map exactly to the original
    images.

    Each crop has an affine map from its pixel coordinates to its image's, both with integer coordinates at pixel
    centers, the convention of every decoder here. :meth:`from_slices` builds the maps of crops sliced out of images
    and optionally resized; any other placement, such as a rotated crop, is given as matrices.

    Attributes
    ----------
    crop_to_image : FloatArray
        Maps ``[[a, b, tx], [c, d, ty]]`` with ``x = a u + b v + tx``, ``y = c u + d v + ty``, shape (N, 2, 3).
    image_indices : IndexArray
        Non-decreasing image of each crop, shape (N,).
    image_sizes : FloatArray
        (width, height) of each image, shape (B, 2); every image index is below B.

    Raises
    ------
    ValueError
        If shapes disagree, the maps are not finite, or the image indices are not non-decreasing in ``[0, B)``.
    """

    crop_to_image: FloatArray
    image_indices: IndexArray
    image_sizes: FloatArray

    def __post_init__(self) -> None:
        count: int = int(self.crop_to_image.shape[0])
        if self.crop_to_image.shape != (count, 2, 3) or not np.all(np.isfinite(self.crop_to_image)):
            raise ValueError(f"crop_to_image must hold finite (N, 2, 3) maps. got {self.crop_to_image.shape}")
        if self.image_indices.shape != (count,) or not np.issubdtype(self.image_indices.dtype, np.integer):
            raise ValueError(f"image_indices must be integers of shape ({count},). got {self.image_indices.shape}")
        if self.image_sizes.ndim != 2 or self.image_sizes.shape[1] != 2 or np.any(self.image_sizes <= 0):
            raise ValueError(f"image_sizes must be positive of shape (B, 2). got {self.image_sizes.shape}")
        image_count: int = int(self.image_sizes.shape[0])
        if count and (self.image_indices[0] < 0 or self.image_indices[-1] >= image_count):
            raise ValueError(f"image indices must lie in [0, {image_count}).")
        if np.any(np.diff(self.image_indices) < 0):
            raise ValueError("image indices must be non-decreasing: crops are ordered image after image.")
        for name in ("crop_to_image", "image_indices", "image_sizes"):
            object.__setattr__(self, name, ReadOnlyArray.of(getattr(self, name)))

    @classmethod
    def from_slices(
        cls,
        regions: Boxes2D,
        crop_sizes: FloatArray,
        image_indices: IndexArray,
        image_sizes: FloatArray,
    ) -> CropPlacement:
        """
        Placement of crops sliced out of images, ``image[y1:y2, x1:x2]``, and possibly resized.

        A crop of width ``w`` resized from columns ``x1`` to ``x2`` maps crop pixel ``u`` to image pixel
        ``x1 + (u + 0.5) (x2 - x1) / w - 0.5``, the half-pixel-center mapping of OpenCV's and Pillow's resizing; an
        unresized crop maps ``u`` to ``x1 + u``.

        Parameters
        ----------
        regions : Boxes2D
            Sliced regions of any format, given by the edges of the pixel block (``x2``, ``y2`` exclusive).
        crop_sizes : FloatArray
            (width, height) of each crop as given to the estimator, shape (N, 2).
        image_indices : IndexArray
            Non-decreasing image of each crop, shape (N,).
        image_sizes : FloatArray
            (width, height) of each image, shape (B, 2).

        Returns
        -------
        CropPlacement
            The placement.

        Raises
        ------
        ValueError
            If ``crop_sizes`` does not have one positive size per region.
        """
        corners: FloatArray = np.asarray(regions.to_format(Box2DFormat.XYXY), dtype=np.float64).reshape(-1, 4)
        sizes: FloatArray = np.asarray(crop_sizes, dtype=np.float64)
        if sizes.shape != (corners.shape[0], 2) or np.any(sizes <= 0):
            raise ValueError(f"crop_sizes must be positive of shape ({corners.shape[0]}, 2). got {sizes.shape}")
        factors: FloatArray = (corners[:, 2:] - corners[:, :2]) / sizes
        offsets: FloatArray = corners[:, :2] + 0.5 * factors - 0.5
        matrices: FloatArray = np.zeros((corners.shape[0], 2, 3), dtype=np.float64)
        matrices[:, 0, 0] = factors[:, 0]
        matrices[:, 1, 1] = factors[:, 1]
        matrices[:, :, 2] = offsets
        return cls(
            crop_to_image=matrices,
            image_indices=np.asarray(image_indices, dtype=np.intp),
            image_sizes=np.asarray(image_sizes, dtype=np.float64),
        )

    def __len__(self) -> int:
        return int(self.crop_to_image.shape[0])
