from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import ClassVar, override

import torch

from ...crop_keypoints import CropKeypoints
from ..keypoint_decoder import KeypointDecoder
from ..rtmpose import RtmPoseParameters
from ..rtmpose.keypoint_decoder import RtmPoseKeypointDecoder
from .parameters import Rtmw3dParameters


class Rtmw3dKeypointDecoder(KeypointDecoder):
    """
    Turns the column, row and depth scores of RTMW3D into keypoint coordinates and their depths from the hips.

    Columns and rows are decoded as those of RTMPose. The best depth bin ``i`` of ``D`` lies ``(2 i / D - 1)`` times
    ``depth_range`` behind the hips, as in ``SimCC3DLabel.decode`` of mmpose at commit 759b39c. rtmlib scales depths by
    the crop height instead of the depth of the bins and so returns other ones.

    Parameters
    ----------
    input_width : int
        Model input width in pixels.
    input_height : int
        Model input height in pixels.
    parameters : Rtmw3dParameters
        Bins and range of the depths, how the best column and row scores combine, and the input alignment.
    """

    DEPTH_SCORES: ClassVar[str] = "simcc_z"
    """Score of every depth bin of each keypoint, shape (N, K, D), from the nearest to the farthest."""

    def __init__(self, input_width: int, input_height: int, parameters: Rtmw3dParameters) -> None:
        super().__init__(parameters.input_alignment)
        self._parameters: Rtmw3dParameters = parameters
        self._planar: RtmPoseKeypointDecoder = RtmPoseKeypointDecoder(
            input_width,
            input_height,
            RtmPoseParameters(
                simcc_split_ratio=parameters.simcc_split_ratio,
                simcc_score_rule=parameters.simcc_score_rule,
                input_alignment=parameters.input_alignment,
            ),
        )

    @property
    @override
    def output_names(self) -> tuple[str, ...]:
        """
        Names of the model outputs the decoder reads.

        Returns
        -------
        tuple[str, ...]
            Output names, in the order the model returns them.
        """
        return (*self._planar.output_names, self.DEPTH_SCORES)

    @property
    @override
    def is_depth_decoded(self) -> bool:
        """
        Whether the keypoints have depths.

        Returns
        -------
        bool
            True.
        """
        return True

    @override
    def unflip(self, outputs: Mapping[str, torch.Tensor], flip_indices: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Undo the mirroring of the scores: keypoints swap sides and columns reverse, while depths stay.

        Parameters
        ----------
        outputs : Mapping[str, torch.Tensor]
            Outputs for flipped inputs.
        flip_indices : torch.Tensor
            ``int64`` index of each keypoint's mirror image, on the device of the outputs.

        Returns
        -------
        dict[str, torch.Tensor]
            Outputs aligned with the original crops.
        """
        return {
            **self._planar.unflip(outputs, flip_indices),
            self.DEPTH_SCORES: outputs[self.DEPTH_SCORES].index_select(1, flip_indices),
        }

    @override
    def decode(self, outputs: Mapping[str, torch.Tensor]) -> CropKeypoints:
        """
        Locate keypoints at the best bins.

        Parameters
        ----------
        outputs : Mapping[str, torch.Tensor]
            ``simcc_x``, ``simcc_y`` and ``simcc_z`` of N crops.

        Returns
        -------
        CropKeypoints
            Keypoints with their depths; those whose score is not positive are invalid.

        Raises
        ------
        ValueError
            If the outputs do not have the keypoints and bins the settings describe.
        """
        keypoints: CropKeypoints = self._planar.decode(outputs)
        depth_scores: torch.Tensor = outputs[self.DEPTH_SCORES]
        expected: tuple[int, ...] = (*keypoints.scores.shape, self._parameters.depth_bin_count)
        if tuple(depth_scores.shape) != expected:
            raise ValueError(f"depth scores must have shape {expected}. got {tuple(depth_scores.shape)}")
        bins: torch.Tensor = depth_scores.argmax(dim=-1).float()
        depths: torch.Tensor = (bins * 2.0 / self._parameters.depth_bin_count - 1.0) * self._parameters.depth_range
        return replace(keypoints, relative_depths=depths)
