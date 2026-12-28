from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar

import numpy as np
import torch
from array_type import BoolArray, FloatArray, IndexArray
from inference_engine import DeviceConstant, HostUploader, widest_float_dtype

from ...coordinates import ImageCoordinateSpace, SpatialCoordinateSpace, SpatialReference
from ...keypoints import Human36mKeypoint, LayoutRestriction
from ...results import PoseBatch
from ..model import PoseModel
from .normalization import MotionBertNormalization
from .settings import LifterSettings


@dataclass(frozen=True, eq=False, kw_only=True)
class MotionBertLifter(PoseModel):
    """
    Lifts 2D Human3.6M-17 motion of tracked persons to 3D with MotionBERT, as its ``infer_wild.py`` does.

    Each track is normalized over all its frames (``crop_scale``, or the image frame), cut into clips of at most
    ``clip_length`` frames, lifted, optionally averaged with the lift of its mirror image (``flip_data``), and made
    root-relative (``rootrel``); otherwise only the depth of the root in each clip's first frame is set to 0, as
    ``infer_wild.py`` does for MotionBERT-Lite, which leaves the depth of the other clips' roots relative to their own
    first frames, not to the track's. Tracks spanning the same number of frames share their model calls, so batching
    never pads a clip and every result equals a per-track run. Output axes are OpenCV's camera convention, the axes of
    the image: x right, y down, z away from the camera.

    ``lift_tensors`` keeps every step on the device without making the host wait: host inputs are uploaded through
    pinned memory, the mirror permutation is uploaded once per device, and image sizes enter as Python numbers.
    ``lift`` ends with the copy of the 3D poses to the host.

    Attributes
    ----------
    settings : LifterSettings
        Normalization, clips, flip test, batch size and the keypoints of the results.
    model : ModelRuntime
        Model taking ``motion`` of shape (B, T, 17, 3) and returning 3D joints of the same shape.
    license : LicenseExpression
        License of the weights with the terms of their training datasets.

    Raises
    ------
    ValueError
        If the model does not take and return one tensor.
    """

    MINIMUM_KEYPOINTS: ClassVar[int] = 4
    """Fewest located keypoints of a whole track that place a person; ``crop_scale`` lifts zeros instead of fewer."""

    settings: LifterSettings

    def __post_init__(self) -> None:
        if len(self.model.input_names) != 1 or len(self.model.output_names) != 1:
            raise ValueError(f"lifting models take and return one tensor. got {self.model.input_names}")

    @property
    def output_space(self) -> SpatialCoordinateSpace:
        """
        Coordinate space of the 3D poses.

        Returns
        -------
        SpatialCoordinateSpace
            Root-relative, or camera-aligned with the root depth of each clip's first frame set to zero (not an
            absolute camera position); OpenCV axes, without a length unit: the output is normalized by the person's
            bounding square or by half the shorter image side. Poses restricted to parts without the root stay
            relative to it, but the space cannot name it.
        """
        if self.settings.parameters.is_root_relative:
            return SpatialCoordinateSpace(
                reference=SpatialReference.ROOT_RELATIVE,
                length_unit=None,
                root=Human36mKeypoint.ROOT if Human36mKeypoint.ROOT in self.layout.keypoints else None,
            )
        return SpatialCoordinateSpace(reference=SpatialReference.CAMERA, length_unit=None)

    def lift(self, frames: PoseBatch[ImageCoordinateSpace]) -> PoseBatch[SpatialCoordinateSpace]:
        """
        Lift every track of a video of Human3.6M-17 poses.

        Each track is lifted over the frames from its first to its last appearance; within them, frames and
        keypoints it lacks enter with confidence 0. Tracks spanning the same number of frames are lifted together.
        Convert other layouts first, e.g. COCO-17 with ``COCO_TO_HUMAN36M``.

        Parameters
        ----------
        frames : PoseBatch[ImageCoordinateSpace]
            Poses with track ids whose images are the consecutive frames of one video, all of one size;
            ``PoseBatch.from_results`` packs the results of single frames.

        Returns
        -------
        PoseBatch[SpatialCoordinateSpace]
            The 3D pose of every row of ``frames``, with its track id, scored by the 2D keypoint scores. Every keypoint
            is valid, also those the 2D pose lacks, which the model infers from the rest of the track; only the poses
            of tracks with fewer than ``MINIMUM_KEYPOINTS`` located keypoints in all their frames are not.

        Raises
        ------
        ValueError
            If the layout is not Human3.6M-17 with all its keypoints, there are no frames, their spaces differ, or the
            persons have no track ids.
        """
        if frames.layout is not self.model_layout:
            hint: str = (
                ""
                if frames.layout.restriction is None
                else "; lifting needs every keypoint, so restrict body_parts on the lifter, not on its input"
            )
            raise ValueError(f"the lifter takes {self.model_layout.name} poses. got {frames.layout.name}{hint}")
        if len(set(frames.spaces)) != 1:
            raise ValueError("the frames of a video must share one coordinate space, and at least one is needed.")
        if frames.track_ids is None:
            raise ValueError("lifting follows persons across frames by their track_ids, which these poses lack.")
        times: IndexArray = frames.image_indices
        # Rows are ordered by frame, so the first row of a track is in its first frame.
        track_ids, first_rows, inverse = np.unique(frames.track_ids, return_index=True, return_inverse=True)
        tracks: IndexArray = inverse.reshape(-1)
        first: IndexArray = times[first_rows]
        last: IndexArray = np.zeros(track_ids.size, dtype=np.int64)
        np.maximum.at(last, tracks, times)
        lengths: IndexArray = last - first + 1
        joints: int = self.model_layout.size
        scores: FloatArray = np.where(frames.is_valid, frames.scores, 0.0)
        # The model takes confidences up to 1, which some 2D models exceed.
        confidences: FloatArray = np.where(frames.is_valid, frames.normalized_scores, 0.0)
        # Whatever unknown keypoints hold carries no meaning, and must not reach the model.
        coordinates: FloatArray = np.where(frames.is_valid[:, :, np.newaxis], frames.coordinates, np.nan)
        located_counts: IndexArray = np.zeros(track_ids.size, dtype=np.int64)
        np.add.at(located_counts, tracks, np.count_nonzero(confidences, axis=1))
        is_lifted: BoolArray = located_counts[tracks] >= self.MINIMUM_KEYPOINTS
        lifted: FloatArray = np.empty((frames.person_count, self.layout.size, 3))
        space: ImageCoordinateSpace = frames.spaces[0]
        row_order: IndexArray = np.argsort(lengths[tracks], kind="stable")
        starts: IndexArray = np.flatnonzero(np.diff(lengths[tracks][row_order], prepend=0))
        for rows in np.split(row_order, starts[1:]) if row_order.size else ():
            # Tracks of one length at a time, over their own spans: memory follows the tracks, not tracks x video.
            group, slots = np.unique(tracks[rows], return_inverse=True)
            offsets: IndexArray = times[rows] - first[tracks[rows]]
            shape: tuple[int, int, int] = (group.size, int(lengths[group[0]]), joints)
            group_coordinates: FloatArray = np.full((*shape, 2), np.nan)
            group_confidences: FloatArray = np.zeros(shape)
            group_coordinates[slots, offsets] = coordinates[rows]
            group_confidences[slots, offsets] = confidences[rows]
            result: torch.Tensor = self.lift_tensors(
                torch.from_numpy(group_coordinates),
                torch.from_numpy(group_confidences),
                (space.width, space.height),
            )
            lifted[rows] = result.detach().cpu().to(torch.float64).numpy()[slots, offsets]
        lifted[~is_lifted] = np.nan
        restriction: LayoutRestriction | None = self.layout.restriction
        return PoseBatch(
            layout=self.layout,
            coordinates=lifted,
            scores=scores if restriction is None else scores[:, restriction.indices],
            is_valid=np.repeat(is_lifted[:, np.newaxis], self.layout.size, axis=1),
            person_scores=frames.person_scores,
            track_ids=frames.track_ids,
            row_groups=frames.row_groups,
            spaces=(self.output_space,) * len(frames),
        )

    def lift_tensors(
        self, keypoints: torch.Tensor, scores: torch.Tensor, image_size: tuple[float, float]
    ) -> torch.Tensor:
        """
        Lift the 2D motion of tracks that all span the same frames, on the device.

        Parameters
        ----------
        keypoints : torch.Tensor
            Pixel coordinates of shape (P, T, 17, 2); NaN is allowed where the confidence is 0.
        scores : torch.Tensor
            Confidence of shape (P, T, 17), 0 for missing keypoints.
        image_size : tuple[float, float]
            (width, height) of the images, used by ``MotionBertNormalization.IMAGE``.

        Returns
        -------
        torch.Tensor
            3D joints of shape (P, T, K, 3) on the model's device, in the units ``normalization`` describes, for the K
            keypoints of ``layout``: 17, or fewer when it is restricted to body parts. Empty without tracks or frames.

        Raises
        ------
        ValueError
            If the shapes do not match, or ``image_size`` is used and not positive and finite.
        """
        joints: int = self.model_layout.size
        if keypoints.ndim != 4 or tuple(keypoints.shape[2:]) != (joints, 2):
            raise ValueError(f"keypoints must have shape (P, T, {joints}, 2). got {tuple(keypoints.shape)}")
        if tuple(scores.shape) != tuple(keypoints.shape[:3]):
            raise ValueError(f"scores must have shape {tuple(keypoints.shape[:3])}. got {tuple(scores.shape)}")
        if self.settings.parameters.normalization is MotionBertNormalization.IMAGE and not all(
            math.isfinite(side) and side > 0 for side in image_size
        ):
            raise ValueError(f"image_size must be positive and finite. got {image_size}")
        device: torch.device = self.device
        dtype: torch.dtype = widest_float_dtype(device)
        if keypoints.numel() == 0:
            return torch.empty((*keypoints.shape[:2], self.layout.size, 3), dtype=dtype, device=device)
        motion: torch.Tensor = self._normalize(
            HostUploader.move(keypoints, device, dtype), HostUploader.move(scores, device, dtype), image_size
        )
        tracks, frames = int(motion.shape[0]), int(motion.shape[1])
        clip_length: int = self.settings.parameters.clip_length
        full: int = frames // clip_length * clip_length
        pieces: list[torch.Tensor] = []
        if full:
            clips: torch.Tensor = motion[:, :full].reshape(-1, clip_length, joints, 3)
            pieces.append(self._lift_clips(clips).reshape(tracks, full, joints, 3))
        if frames > full:
            pieces.append(self._lift_clips(motion[:, full:]))
        lifted: torch.Tensor = self._narrow(torch.cat(pieces, dim=1), 2)
        if self.settings.parameters.normalization is MotionBertNormalization.IMAGE:
            width, height = image_size
            scaled: torch.Tensor = lifted * (min(width, height) / 2.0)
            lifted = torch.stack((scaled[..., 0] + width / 2.0, scaled[..., 1] + height / 2.0, scaled[..., 2]), dim=-1)
        return lifted

    @cached_property
    def _flip_indices(self) -> DeviceConstant:
        return DeviceConstant(self.model_layout.flip_permutation)

    def _normalize(
        self, keypoints: torch.Tensor, scores: torch.Tensor, image_size: tuple[float, float]
    ) -> torch.Tensor:
        match self.settings.parameters.normalization:
            case MotionBertNormalization.IMAGE:
                width, height = image_size
                half_side: float = min(width, height) / 2.0
                normalized: torch.Tensor = torch.stack(
                    ((keypoints[..., 0] - width / 2.0) / half_side, (keypoints[..., 1] - height / 2.0) / half_side),
                    dim=-1,
                )
                return torch.cat((torch.nan_to_num(normalized), scores[..., None]), dim=-1)
            case MotionBertNormalization.BOUNDING_SQUARE:
                is_known: torch.Tensor = (scores != 0.0)[..., None]
                low: torch.Tensor = torch.where(is_known, keypoints, float("inf")).amin(dim=(1, 2))
                high: torch.Tensor = torch.where(is_known, keypoints, float("-inf")).amax(dim=(1, 2))
                scale: torch.Tensor = (high - low).amax(dim=-1)
                is_usable: torch.Tensor = (is_known.sum(dim=(1, 2, 3)) >= self.MINIMUM_KEYPOINTS) & (scale > 0.0)
                safe_scale: torch.Tensor = torch.where(is_usable, scale, 1.0)
                corner: torch.Tensor = torch.where(is_usable[:, None], (low + high - safe_scale[:, None]) / 2.0, 0.0)
                normalized = ((keypoints - corner[:, None, None]) / safe_scale[:, None, None, None] - 0.5) * 2.0
                motion: torch.Tensor = torch.cat((torch.nan_to_num(normalized), scores[..., None]), dim=-1)
                return torch.where(is_usable[:, None, None, None], motion.clamp(-1.0, 1.0), 0.0)

    def _lift_clips(self, clips: torch.Tensor) -> torch.Tensor:
        is_flip_test: bool = self.settings.parameters.is_flip_test
        batch_size: int = self.settings.execution.batch_size
        step: int = batch_size // 2 if is_flip_test else batch_size
        outputs: list[torch.Tensor] = []
        for start in range(0, int(clips.shape[0]), step):
            chunk: torch.Tensor = clips[start : start + step]
            count: int = int(chunk.shape[0])
            inputs: torch.Tensor = torch.cat((chunk, self._mirror(chunk))) if is_flip_test else chunk
            result: torch.Tensor = self.model.run_tensors({self.model.input_names[0]: inputs})[
                self.model.output_names[0]
            ].to(chunk.dtype)
            if is_flip_test:
                result = (result[:count] + self._mirror(result[count:])) / 2.0
            if self.settings.parameters.is_root_relative:
                result = torch.cat((torch.zeros_like(result[:, :, :1]), result[:, :, 1:]), dim=2)
            else:
                anchor: torch.Tensor = torch.zeros_like(result)
                anchor[:, 0, 0, 2] = result[:, 0, 0, 2]
                result = result - anchor
            outputs.append(result)
        return torch.cat(outputs)

    def _mirror(self, motion: torch.Tensor) -> torch.Tensor:
        swapped: torch.Tensor = motion.index_select(2, self._flip_indices.on(motion.device, torch.int64))
        return torch.cat((-swapped[..., :1], swapped[..., 1:]), dim=-1)
