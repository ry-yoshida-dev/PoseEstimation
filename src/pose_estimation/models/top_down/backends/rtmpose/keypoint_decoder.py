from __future__ import annotations

from collections.abc import Mapping

import torch

from .....input_sampling import InputAlignment
from ...crop_keypoints import CropKeypoints
from ..keypoint_decoder import KeypointDecoder
from .output import RtmPoseOutput
from .score_rule import RtmPoseScoreRule


class RtmPoseKeypointDecoder(KeypointDecoder):
    """
    Turns the column and row scores RTMPose, RTMW and DWPose return (SimCC) into keypoint coordinates.

    The model scores ``W * split_ratio`` horizontal and ``H * split_ratio`` vertical bins per keypoint; the decoder
    takes the best bin of each axis (mmpose ``SimCCLabel.decode`` with ``get_simcc_maximum``, commit 759b39c), so a
    keypoint at bin ``i`` lies at input pixel ``i / split_ratio``.

    Parameters
    ----------
    input_width : int
        Model input width in pixels.
    input_height : int
        Model input height in pixels.
    split_ratio : float
        Bins per input pixel, 2.0 for every RTMPose codec (``SimCCLabel(simcc_split_ratio=2.0)``).
    score_rule : RtmPoseScoreRule
        How the peaks of both axes combine into the score.
    input_alignment : InputAlignment
        How input pixels align with the crop region: ``STANDARD``, as RTMPose is trained.

    Raises
    ------
    ValueError
        If a size or the split ratio is not positive.
    """

    def __init__(
        self,
        input_width: int,
        input_height: int,
        split_ratio: float = 2.0,
        score_rule: RtmPoseScoreRule = RtmPoseScoreRule.MINIMUM,
        input_alignment: InputAlignment = InputAlignment.STANDARD,
    ) -> None:
        if input_width <= 0 or input_height <= 0 or not split_ratio > 0.0:
            raise ValueError(
                f"sizes and split_ratio must be positive. got {input_width}, {input_height}, {split_ratio}"
            )
        self.input_width: int = input_width
        self.input_height: int = input_height
        self.split_ratio: float = split_ratio
        self.score_rule: RtmPoseScoreRule = score_rule
        self._input_alignment: InputAlignment = input_alignment

    @property
    def output_names(self) -> tuple[str, ...]:
        """
        Names of the graph outputs the decoder reads.

        Returns
        -------
        tuple[str, ...]
            Output names, in the order the decoder reads them.
        """
        return (RtmPoseOutput.SIMCC_X.value, RtmPoseOutput.SIMCC_Y.value)

    @property
    def input_alignment(self) -> InputAlignment:
        """
        How input pixels align with the crop region.

        Returns
        -------
        InputAlignment
            The alignment given at construction.
        """
        return self._input_alignment

    def unflip(self, outputs: Mapping[str, torch.Tensor], flip_indices: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Undo the mirroring of SimCC vectors.

        Mirror SimCC vectors back, as mmpose's ``flip_vectors`` does: keypoints swap with their mirror images and the
        horizontal bins reverse.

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
            RtmPoseOutput.SIMCC_X.value: outputs[RtmPoseOutput.SIMCC_X.value].index_select(1, flip_indices).flip(-1),
            RtmPoseOutput.SIMCC_Y.value: outputs[RtmPoseOutput.SIMCC_Y.value].index_select(1, flip_indices),
        }

    def decode(self, outputs: Mapping[str, torch.Tensor]) -> CropKeypoints:
        """
        Locate keypoints at the best bins.

        Parameters
        ----------
        outputs : Mapping[str, torch.Tensor]
            ``simcc_x`` of shape (N, K, W * split_ratio) and ``simcc_y`` of shape (N, K, H * split_ratio).

        Returns
        -------
        CropKeypoints
            Keypoints as fractions ``bin / split_ratio / input_size`` of the crop; keypoints whose score is not
            positive are invalid, as mmpose sets their location to -1.

        Raises
        ------
        ValueError
            If the outputs do not have matching shapes (N, K, L).
        """
        simcc_x: torch.Tensor = outputs[RtmPoseOutput.SIMCC_X.value]
        simcc_y: torch.Tensor = outputs[RtmPoseOutput.SIMCC_Y.value]
        if simcc_x.ndim != 3 or simcc_y.ndim != 3 or simcc_x.shape[:2] != simcc_y.shape[:2]:
            raise ValueError(f"SimCC outputs must have shapes (N, K, L). got {simcc_x.shape} and {simcc_y.shape}")
        peak_x, bin_x = simcc_x.float().max(dim=-1)
        peak_y, bin_y = simcc_y.float().max(dim=-1)
        scores: torch.Tensor = self.score_rule.combine(peak_x, peak_y)
        fractions: torch.Tensor = torch.stack(
            (
                bin_x.float() / (self.input_width * self.split_ratio),
                bin_y.float() / (self.input_height * self.split_ratio),
            ),
            dim=-1,
        )
        return CropKeypoints(fractions=fractions, scores=scores, is_valid=scores > 0.0)
