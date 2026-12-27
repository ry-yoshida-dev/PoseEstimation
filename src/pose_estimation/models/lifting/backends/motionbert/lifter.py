from __future__ import annotations

import numpy as np
import torch
from array_type import BoolArray, FloatArray, IndexArray
from inference_engine import DeviceConstant, GraphRuntime, HostUpload, WidestFloat
from license_kit import UseAssessment

from .....coordinates import ImageCoordinateSpace, SpatialCoordinateSpace, SpatialReference
from .....keypoints import Human36mKeypoint, KeypointLayout, LayoutRestriction, StandardLayout
from .....result import PoseBatch
from .....runtime import PoseModel
from .normalization import MotionBertNormalization


class MotionBertLifter(PoseModel):
    """
    Lifts 2D Human3.6M-17 motion of tracked persons to 3D with MotionBERT, as its ``infer_wild.py`` does.

    Each track is normalized over all its frames (``crop_scale``, or the image frame), cut into clips of at most
    ``clip_length`` frames, lifted, optionally averaged with the lift of its mirror image (``flip_data``), and made
    root-relative (``rootrel``); otherwise only the depth of the root in each clip's first frame is set to 0, as
    ``infer_wild.py`` does for MotionBERT-Lite, which leaves the depth of the other clips' roots relative to their own
    first frames, not to the track's. Clips of equal length of all tracks run
    in the same model calls, so batching never pads a clip and every result equals a per-track run. Output axes are
    OpenCV's camera convention, the axes of the image: x right, y down, z away from the camera.

    ``lift_tensors`` keeps every step on the device without making the host wait: host inputs are uploaded through
    pinned memory, the mirror permutation is uploaded once per device, and image sizes enter as Python numbers.
    ``lift`` ends with the copy of the 3D poses to the host.

    Parameters
    ----------
    graph : GraphRuntime
        Model taking ``motion`` of shape (B, T, 17, 3) and returning 3D joints of the same shape.
    layout : KeypointLayout
        Keypoint layout of the 3D poses: Human3.6M-17, or a restriction of it to body parts, to which the lifted
        joints are narrowed on the device. The 2D input always needs all 17 keypoints.
    normalization : MotionBertNormalization
        Normalization of the 2D input and scale of the 3D output.
    is_flip_test : bool
        Whether each clip is also lifted mirrored and the results averaged (``flip: True`` in MotionBERT's configs).
    is_root_relative : bool
        Whether the root joint is set to the origin in every frame (``rootrel: True`` for MotionBERT, ``False`` for
        MotionBERT-Lite, whose clips have their first frame's root depth set to 0 instead).
    clip_length : int
        Frames per model call, at most the model's 243.
    max_batch_size : int
        Most clips per model call, mirrored ones included.
    use_assessment : UseAssessment | None
        Assessment of the intended use of the weights, when a use policy was checked.

    Raises
    ------
    ValueError
        If the graph does not take and return one tensor, ``layout`` is of another format, or ``clip_length`` or
        ``max_batch_size`` is too small.
    """

    LAYOUT: StandardLayout = StandardLayout.HUMAN36M_17

    def __init__(
        self,
        *,
        graph: GraphRuntime,
        layout: KeypointLayout = LAYOUT.layout,
        normalization: MotionBertNormalization = MotionBertNormalization.BOUNDING_SQUARE,
        is_flip_test: bool = True,
        is_root_relative: bool = True,
        clip_length: int = 243,
        max_batch_size: int = 32,
        use_assessment: UseAssessment | None = None,
    ) -> None:
        if len(graph.input_names) != 1 or len(graph.output_names) != 1:
            raise ValueError(f"lifting graphs take and return one tensor. got {graph.input_names}")
        if layout.full is not self.LAYOUT.layout:
            raise ValueError(f"the lifter returns {self.LAYOUT.value} poses. got {layout.name}")
        if clip_length <= 0 or max_batch_size < (2 if is_flip_test else 1):
            raise ValueError(f"clip_length and max_batch_size are too small. got {clip_length}, {max_batch_size}")
        super().__init__(graph, layout, use_assessment)
        self._normalization: MotionBertNormalization = normalization
        self._is_flip_test: bool = is_flip_test
        self._is_root_relative: bool = is_root_relative
        self._clip_length: int = clip_length
        self._max_batch_size: int = max_batch_size
        self._flip_indices: DeviceConstant = DeviceConstant(self.model_layout.flip_permutation)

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
        if self._is_root_relative:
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
            The 3D pose of every row of ``frames``, with its track id, scored by the 2D keypoint scores.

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
        track_ids, track_inverse = np.unique(frames.track_ids, return_inverse=True)
        tracks: IndexArray = track_inverse.reshape(-1)
        times: IndexArray = frames.image_indices
        track_count, frame_count, joints = track_ids.size, len(frames), self.model_layout.size
        coordinates: FloatArray = np.full((track_count, frame_count, joints, 2), np.nan)
        scores: FloatArray = np.zeros((track_count, frame_count, joints))
        is_present: BoolArray = np.zeros((track_count, frame_count), dtype=np.bool_)
        coordinates[tracks, times] = frames.coordinates
        scores[tracks, times] = np.where(frames.is_valid, frames.scores, 0.0)
        is_present[tracks, times] = True
        first: IndexArray = np.argmax(is_present, axis=1)
        lengths: IndexArray = frame_count - np.argmax(is_present[:, ::-1], axis=1) - first
        lifted: FloatArray = np.full((track_count, frame_count, self.layout.size, 3), np.nan)
        space: ImageCoordinateSpace = frames.spaces[0]
        for length in np.unique(lengths):
            group: IndexArray = np.flatnonzero(lengths == length)
            spans: IndexArray = first[group, np.newaxis] + np.arange(int(length))
            result: torch.Tensor = self.lift_tensors(
                torch.from_numpy(coordinates[group[:, np.newaxis], spans]),
                torch.from_numpy(scores[group[:, np.newaxis], spans]),
                (space.width, space.height),
            )
            lifted[group[:, np.newaxis], spans] = result.detach().cpu().to(torch.float64).numpy()
        restriction: LayoutRestriction | None = self.layout.restriction
        lifted_scores: FloatArray = scores[tracks, times]
        return PoseBatch(
            layout=self.layout,
            coordinates=lifted[tracks, times],
            scores=lifted_scores if restriction is None else lifted_scores[:, restriction.indices],
            is_valid=np.ones((frames.person_count, self.layout.size), dtype=np.bool_),
            person_scores=frames.person_scores,
            track_ids=frames.track_ids,
            row_groups=frames.row_groups,
            spaces=(self.output_space,) * frame_count,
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
            keypoints of ``layout``: 17, or fewer when it is restricted to body parts.

        Raises
        ------
        ValueError
            If the shapes do not match.
        """
        joints: int = self.model_layout.size
        if keypoints.ndim != 4 or tuple(keypoints.shape[2:]) != (joints, 2):
            raise ValueError(f"keypoints must have shape (P, T, {joints}, 2). got {tuple(keypoints.shape)}")
        if tuple(scores.shape) != tuple(keypoints.shape[:3]):
            raise ValueError(f"scores must have shape {tuple(keypoints.shape[:3])}. got {tuple(scores.shape)}")
        device: torch.device = self.device
        dtype: torch.dtype = WidestFloat.of(device)
        motion: torch.Tensor = self._normalize(
            HostUpload.move(keypoints, device, dtype), HostUpload.move(scores, device, dtype), image_size
        )
        tracks, frames = int(motion.shape[0]), int(motion.shape[1])
        full: int = frames // self._clip_length * self._clip_length
        pieces: list[torch.Tensor] = []
        if full:
            clips: torch.Tensor = motion[:, :full].reshape(-1, self._clip_length, joints, 3)
            pieces.append(self._lift_clips(clips).reshape(tracks, full, joints, 3))
        if frames > full:
            pieces.append(self._lift_clips(motion[:, full:]))
        lifted: torch.Tensor = self._narrow(
            torch.cat(pieces, dim=1) if pieces else motion.new_zeros((tracks, 0, joints, 3)), 2
        )
        if self._normalization is MotionBertNormalization.IMAGE:
            width, height = image_size
            scaled: torch.Tensor = lifted * (min(width, height) / 2.0)
            lifted = torch.stack((scaled[..., 0] + width / 2.0, scaled[..., 1] + height / 2.0, scaled[..., 2]), dim=-1)
        return lifted

    def _normalize(
        self, keypoints: torch.Tensor, scores: torch.Tensor, image_size: tuple[float, float]
    ) -> torch.Tensor:
        match self._normalization:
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
                is_usable: torch.Tensor = (is_known.sum(dim=(1, 2, 3)) >= 4) & (scale > 0.0)
                safe_scale: torch.Tensor = torch.where(is_usable, scale, 1.0)
                corner: torch.Tensor = torch.where(is_usable[:, None], (low + high - safe_scale[:, None]) / 2.0, 0.0)
                normalized = ((keypoints - corner[:, None, None]) / safe_scale[:, None, None, None] - 0.5) * 2.0
                motion: torch.Tensor = torch.cat((torch.nan_to_num(normalized), scores[..., None]), dim=-1)
                return torch.where(is_usable[:, None, None, None], motion.clamp(-1.0, 1.0), 0.0)

    def _lift_clips(self, clips: torch.Tensor) -> torch.Tensor:
        step: int = self._max_batch_size // 2 if self._is_flip_test else self._max_batch_size
        outputs: list[torch.Tensor] = []
        for start in range(0, int(clips.shape[0]), step):
            chunk: torch.Tensor = clips[start : start + step]
            count: int = int(chunk.shape[0])
            inputs: torch.Tensor = torch.cat((chunk, self._mirror(chunk))) if self._is_flip_test else chunk
            result: torch.Tensor = self._graph.run_tensors({self._graph.input_names[0]: inputs})[
                self._graph.output_names[0]
            ].to(chunk.dtype)
            if self._is_flip_test:
                result = (result[:count] + self._mirror(result[count:])) / 2.0
            if self._is_root_relative:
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
