from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray, FloatArray, IndexArray

from ..coordinates import ImageCoordinateSpace, SpatialCoordinateSpace, SpatialReference
from ..keypoints import KeypointLayout
from ..results import PoseBatch
from .body_proportions import BodyProportions


@dataclass(frozen=True, kw_only=True)
class SpatialPoseReconstructor:
    """
    Turns 2D poses with relative depths, as RTMW3D returns them, into 3D poses in meters.

    A keypoint at pixel ``u`` whose relative depth is ``z`` lies at ``(d + z) K^-1 (u, 1)`` for the camera matrix ``K``
    and the distance ``d`` of the person's hips. Unless given, ``d`` is the distance at which the squared lengths of the
    limbs and the torso add up to those of ``body``, the positive root of a quadratic equation. Without a camera, the
    pose is a parallel projection at the scale found in the same way.

    Attributes
    ----------
    body : BodyProportions
        Size of the persons. Distances and sizes are proportional to its stature.
    minimum_score : float
        Lowest score of the keypoints that tell the size of a person; the others are reconstructed all the same.

    Raises
    ------
    ValueError
        If ``minimum_score`` is not finite.
    """

    body: BodyProportions = field(default_factory=BodyProportions)
    minimum_score: float = 0.3

    def __post_init__(self) -> None:
        if not math.isfinite(self.minimum_score):
            raise ValueError(f"minimum_score must be finite. got {self.minimum_score}")

    def reconstruct(
        self,
        poses: PoseBatch[ImageCoordinateSpace],
        camera_matrices: FloatArray | None = None,
        root_depths: FloatArray | None = None,
    ) -> PoseBatch[SpatialCoordinateSpace]:
        """
        Reconstruct the 3D pose of every person.

        Parameters
        ----------
        poses : PoseBatch[ImageCoordinateSpace]
            Poses with ``relative_depths``, with the hips and, unless ``root_depths`` are given, the limbs.
        camera_matrices : FloatArray | None
            Intrinsic matrix ``K`` of the images without distortion, for pixels whose centers have integer coordinates,
            as OpenCV's: shape (3, 3) for all images or (B, 3, 3). None places every pose around its hips instead of in
            front of the camera.
        root_depths : FloatArray | None
            Known distance in meters of each person's hips along the optical axis, shape (N,). None finds it from
            ``body``.

        Returns
        -------
        PoseBatch[SpatialCoordinateSpace]
            One 3D pose per row in OpenCV's axes and meters, relative to the camera, or without ``camera_matrices`` to
            the midpoint of the hips. Persons whose size or distance cannot be told have no valid keypoint.

        Raises
        ------
        ValueError
            If the poses have no relative depths, their layout lacks a keypoint needed, a shape is wrong, a camera
            matrix is not invertible, or ``root_depths`` come without ``camera_matrices``.
        """
        if poses.relative_depths is None:
            raise ValueError("the poses have no relative depths; estimate them with a model such as RTMW3D.")
        if root_depths is not None and camera_matrices is None:
            raise ValueError("root_depths need camera_matrices, which tell where a pixel lies at a depth.")
        if root_depths is not None and root_depths.shape != (poses.person_count,):
            raise ValueError(f"root_depths must have shape ({poses.person_count},). got {root_depths.shape}")
        depths: FloatArray = np.where(poses.is_valid, poses.relative_depths, np.nan).astype(np.float64)
        pixels: FloatArray = self._centered_pixels(poses)
        # A point of the pose is directions * scale + offsets, with one unknown scale per person.
        directions: FloatArray
        offsets: FloatArray
        if camera_matrices is None:
            hips: IndexArray = self._hips(poses.layout)
            directions = np.concatenate(
                (pixels - pixels[:, hips].mean(axis=1, keepdims=True), np.zeros((*depths.shape, 1))), axis=2
            )
            offsets = np.zeros_like(directions)
            offsets[:, :, 2] = depths - depths[:, hips].mean(axis=1, keepdims=True)
        else:
            directions = self._rays(poses, pixels, camera_matrices)
            offsets = directions * depths[:, :, np.newaxis]
        scales: FloatArray = (
            self._scales(poses, directions, offsets) if root_depths is None else root_depths.astype(np.float64)
        )
        coordinates: FloatArray = directions * scales[:, np.newaxis, np.newaxis] + offsets
        is_valid: BoolArray = poses.is_valid & np.isfinite(coordinates).all(axis=2) & (scales > 0.0)[:, np.newaxis]
        if camera_matrices is not None:
            is_valid &= coordinates[:, :, 2] > 0.0
        reference: SpatialReference = (
            SpatialReference.ROOT_RELATIVE if camera_matrices is None else SpatialReference.CAMERA
        )
        return PoseBatch(
            layout=poses.layout,
            coordinates=np.where(is_valid[:, :, np.newaxis], coordinates, np.nan),
            scores=np.where(is_valid, poses.scores, 0.0),
            is_valid=is_valid,
            person_scores=poses.person_scores,
            track_ids=poses.track_ids,
            row_groups=poses.row_groups,
            spaces=(SpatialCoordinateSpace(reference=reference),) * len(poses),
        )

    def _scales(
        self, poses: PoseBatch[ImageCoordinateSpace], directions: FloatArray, offsets: FloatArray
    ) -> FloatArray:
        """
        Scale of each person at which its squared segment lengths add up to those of the body, NaN where there is none.
        """
        segments, lengths = self.body.segments(poses.layout)
        starts: IndexArray = segments[:, 0]
        ends: IndexArray = segments[:, 1]
        is_reliable: BoolArray = poses.is_valid & (poses.scores >= self.minimum_score)
        is_used: BoolArray = is_reliable[:, starts] & is_reliable[:, ends]
        slopes: FloatArray = np.where(is_used[:, :, np.newaxis], directions[:, starts] - directions[:, ends], 0.0)
        constants: FloatArray = np.where(is_used[:, :, np.newaxis], offsets[:, starts] - offsets[:, ends], 0.0)
        # Sum over the segments of |slope * scale + constant|^2 = length^2.
        quadratic: FloatArray = np.square(slopes).sum(axis=(1, 2))
        half_linear: FloatArray = (slopes * constants).sum(axis=(1, 2))
        remainder: FloatArray = np.square(constants).sum(axis=(1, 2)) - np.where(is_used, np.square(lengths), 0.0).sum(
            axis=1
        )
        discriminants: FloatArray = np.square(half_linear) - quadratic * remainder
        is_solvable: BoolArray = (quadratic > 0.0) & (discriminants >= 0.0)
        roots: FloatArray = (np.sqrt(np.where(is_solvable, discriminants, 0.0)) - half_linear) / np.where(
            is_solvable, quadratic, 1.0
        )
        return np.where(is_solvable & (roots > 0.0), roots, np.nan)

    @staticmethod
    def _hips(layout: KeypointLayout) -> IndexArray:
        names: list[str] = [name.lower() for name in layout.names]
        if "left_hip" not in names or "right_hip" not in names:
            raise ValueError(f"poses are placed around their hips, which {layout.name} lacks.")
        return np.array([names.index("left_hip"), names.index("right_hip")], dtype=np.intp)

    @staticmethod
    def _centered_pixels(poses: PoseBatch[ImageCoordinateSpace]) -> FloatArray:
        shifts: FloatArray = np.array(
            [space.pixel_origin.edge_offset - 0.5 for space in poses.spaces], dtype=np.float64
        )
        coordinates: FloatArray = np.where(poses.is_valid[:, :, np.newaxis], poses.coordinates, np.nan)
        return coordinates.astype(np.float64) + shifts[poses.image_indices, np.newaxis, np.newaxis]

    @staticmethod
    def _rays(poses: PoseBatch[ImageCoordinateSpace], pixels: FloatArray, camera_matrices: FloatArray) -> FloatArray:
        """
        Points at depth 1 the pixels show, shape (N, K, 3).
        """
        images: int = len(poses)
        if camera_matrices.shape not in ((3, 3), (images, 3, 3)):
            raise ValueError(f"camera_matrices must have shape (3, 3) or ({images}, 3, 3). got {camera_matrices.shape}")
        matrices: FloatArray = np.broadcast_to(camera_matrices.astype(np.float64), (images, 3, 3))
        if not np.all(np.isfinite(matrices)) or np.any(np.linalg.det(matrices) == 0.0):
            raise ValueError("camera_matrices must be finite and invertible.")
        inverses: FloatArray = np.linalg.inv(matrices)[poses.image_indices]
        homogeneous: FloatArray = np.concatenate((pixels, np.ones((*pixels.shape[:2], 1))), axis=2)
        rays: FloatArray = np.einsum("nij,nkj->nki", inverses, homogeneous)
        return rays / rays[:, :, 2:]
