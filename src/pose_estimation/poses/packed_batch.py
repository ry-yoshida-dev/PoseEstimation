from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray, IndexArray
from geometry.planar import Box2dConverter, Box2DFormat

from ..keypoints import KeypointLayout
from ..read_only_array import ReadOnlyArray
from .batch import PoseBatch
from .coordinate_spaces import ImageCoordinateSpace
from .pixel_origin import PixelOrigin


@dataclass(frozen=True, eq=False)
class PackedPoseBatch:
    """
    2D poses of the persons of several images, as the NumPy entry points of the estimators return them.

    This is the result of every estimator for a batch of images: the persons of all images form one array, as the
    model computed them, and ``offsets`` marks where each image's persons start (compressed sparse rows), so image
    ``b`` owns rows ``offsets[b]:offsets[b + 1]``. :meth:`image` views one image as a ``PoseBatch`` when needed. Arrays
    are stored as read-only views.

    Attributes
    ----------
    layout : KeypointLayout
        Keypoint layout of every pose.
    coordinates : FloatArray
        Pixel coordinates (x, y) in each person's image, shape (N, K, 2); NaN where a keypoint is not valid.
    scores : FloatArray
        Per-keypoint confidence, shape (N, K); 0 where a keypoint is not valid.
    is_valid : BoolArray
        Whether each keypoint was located, shape (N, K).
    offsets : IndexArray
        Non-decreasing first rows of the images, shape (B + 1,), from 0 to N.
    image_sizes : FloatArray
        (width, height) of each image in pixels, shape (B, 2).
    boxes : FloatArray | None
        Person boxes as x1, y1, x2, y2 (``Box2DFormat.XYXY``), shape (N, 4): the boxes a top-down estimator cropped
        or a one-stage estimator detected; None when there are none.
    person_scores : FloatArray | None
        Per-person confidence, shape (N,), such as detection scores; None when unknown.
    pixel_origin : PixelOrigin
        Where integer coordinates sit within a pixel; mmpose and transformers decode to pixel centers.

    Raises
    ------
    TypeError
        If an array has the wrong dtype family.
    ValueError
        If shapes disagree, the offsets are not non-decreasing from 0 to N, sizes are not positive, or valid
        keypoints are not finite.
    """

    layout: KeypointLayout
    coordinates: FloatArray
    scores: FloatArray
    is_valid: BoolArray
    offsets: IndexArray
    image_sizes: FloatArray
    boxes: FloatArray | None = None
    person_scores: FloatArray | None = None
    pixel_origin: PixelOrigin = PixelOrigin.PIXEL_CENTER

    def __post_init__(self) -> None:
        count: int = self._validate_keypoints()
        self._validate_images(count)
        if self.boxes is not None and self.boxes.shape != (count, 4):
            raise ValueError(f"boxes must have shape ({count}, 4). got {self.boxes.shape}")
        if self.person_scores is not None and self.person_scores.shape != (count,):
            raise ValueError(f"person_scores must have shape ({count},). got {self.person_scores.shape}")
        for name in ("coordinates", "scores", "is_valid", "offsets", "image_sizes", "boxes", "person_scores"):
            values: np.ndarray | None = getattr(self, name)
            if values is not None:
                object.__setattr__(self, name, ReadOnlyArray.of(values))

    def _validate_keypoints(self) -> int:
        expected: tuple[int, int] = (self.layout.size, 2)
        if self.coordinates.ndim != 3 or self.coordinates.shape[1:] != expected:
            raise ValueError(f"coordinates must have shape (N, {expected[0]}, 2). got {self.coordinates.shape}")
        if not np.issubdtype(self.coordinates.dtype, np.floating) or not np.issubdtype(self.scores.dtype, np.floating):
            raise TypeError(f"coordinates and scores must be floating point. got {self.coordinates.dtype}")
        count: int = int(self.coordinates.shape[0])
        if self.scores.shape != (count, expected[0]) or self.is_valid.shape != (count, expected[0]):
            raise ValueError(f"scores and is_valid must have shape ({count}, {expected[0]}).")
        if self.is_valid.dtype != np.bool_:
            raise TypeError(f"is_valid must be boolean. got {self.is_valid.dtype}")
        if not np.all(np.isfinite(self.coordinates[self.is_valid])):
            raise ValueError("valid keypoints must have finite coordinates.")
        return count

    def _validate_images(self, count: int) -> None:
        if self.offsets.ndim != 1 or self.offsets.size == 0 or not np.issubdtype(self.offsets.dtype, np.integer):
            raise ValueError(f"offsets must be a non-empty integer vector. got {self.offsets.shape}")
        if self.offsets[0] != 0 or self.offsets[-1] != count or np.any(np.diff(self.offsets) < 0):
            raise ValueError(f"offsets must be non-decreasing from 0 to {count}.")
        if self.image_sizes.shape != (self.offsets.size - 1, 2):
            raise ValueError(f"image_sizes must have shape ({self.offsets.size - 1}, 2). got {self.image_sizes.shape}")
        if not np.all(np.isfinite(self.image_sizes) & (self.image_sizes > 0)):
            raise ValueError("image sizes must be positive and finite.")

    def __len__(self) -> int:
        return int(self.coordinates.shape[0])

    @property
    def image_count(self) -> int:
        """
        Number of images.

        Returns
        -------
        int
            B.
        """
        return int(self.offsets.size - 1)

    @property
    def person_counts(self) -> IndexArray:
        """
        Number of persons of each image.

        Returns
        -------
        IndexArray
            Counts of shape (B,).
        """
        return np.diff(self.offsets)

    @property
    def image_indices(self) -> IndexArray:
        """
        Image of each person.

        Returns
        -------
        IndexArray
            Indices of shape (N,).
        """
        return np.repeat(np.arange(self.image_count, dtype=np.intp), self.person_counts)

    def boxes_in(self, box_format: Box2DFormat) -> FloatArray | None:
        """
        Convert the person boxes to a format of choice.

        Parameters
        ----------
        box_format : Box2DFormat
            Format to return.

        Returns
        -------
        FloatArray | None
            Boxes of shape (N, 4), or None when there are none.
        """
        return None if self.boxes is None else Box2dConverter.convert(self.boxes, Box2DFormat.XYXY, box_format)

    def space_of(self, index: int) -> ImageCoordinateSpace:
        """
        Coordinate space of one image.

        Parameters
        ----------
        index : int
            Image index.

        Returns
        -------
        ImageCoordinateSpace
            Its size and pixel origin.
        """
        width, height = self.image_sizes[index]
        return ImageCoordinateSpace(width=float(width), height=float(height), pixel_origin=self.pixel_origin)

    def image(self, index: int) -> PoseBatch[ImageCoordinateSpace]:
        """
        View the persons of one image as a batch, without copying the packed arrays.

        Parameters
        ----------
        index : int
            Image index in ``[0, B)``.

        Returns
        -------
        PoseBatch[ImageCoordinateSpace]
            Its persons.

        Raises
        ------
        IndexError
            If ``index`` is out of range.
        """
        if not 0 <= index < self.image_count:
            raise IndexError(f"image index {index} is out of range for {self.image_count} images.")
        rows: slice = slice(int(self.offsets[index]), int(self.offsets[index + 1]))
        return PoseBatch.create(
            self.layout,
            self.space_of(index),
            self.coordinates[rows],
            scores=self.scores[rows],
            is_valid=self.is_valid[rows],
            person_scores=None if self.person_scores is None else self.person_scores[rows],
            boxes=None if self.boxes is None else self.boxes[rows],
        )

    def images(self) -> tuple[PoseBatch[ImageCoordinateSpace], ...]:
        """
        Every image's persons as a batch.

        Returns
        -------
        tuple[PoseBatch[ImageCoordinateSpace], ...]
            One batch per image, in image order.
        """
        return tuple(self.image(index) for index in range(self.image_count))
