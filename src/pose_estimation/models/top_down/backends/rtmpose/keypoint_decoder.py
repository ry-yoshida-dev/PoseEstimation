from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

import torch

from ...crop_keypoints import CropKeypoints
from ..keypoint_decoder import KeypointDecoder
from .parameters import RtmPoseParameters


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
    parameters : RtmPoseParameters
        Bins per input pixel, how the peaks of both axes combine into the score, and the input alignment.
    """

    COLUMN_SCORES: ClassVar[str] = "simcc_x"
    """Score of every column bin of each keypoint, shape (N, K, W * split_ratio); named by mmdeploy's exports."""
    ROW_SCORES: ClassVar[str] = "simcc_y"
    """Score of every row bin of each keypoint, shape (N, K, H * split_ratio)."""

    def __init__(self, input_width: int, input_height: int, parameters: RtmPoseParameters) -> None:
        super().__init__(parameters.input_alignment)
        self._parameters: RtmPoseParameters = parameters
        self._column_count: float = input_width * parameters.simcc_split_ratio
        self._row_count: float = input_height * parameters.simcc_split_ratio

    @property
    def output_names(self) -> tuple[str, ...]:
        """
        Names of the model outputs the decoder reads.

        Returns
        -------
        tuple[str, ...]
            Output names, in the order the decoder reads them.
        """
        return (self.COLUMN_SCORES, self.ROW_SCORES)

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
            self.COLUMN_SCORES: outputs[self.COLUMN_SCORES].index_select(1, flip_indices).flip(-1),
            self.ROW_SCORES: outputs[self.ROW_SCORES].index_select(1, flip_indices),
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
            If the outputs do not have matching shapes (N, K, L), or not the bins of the input size and split ratio,
            which would scale every keypoint.
        """
        simcc_x: torch.Tensor = outputs[self.COLUMN_SCORES]
        simcc_y: torch.Tensor = outputs[self.ROW_SCORES]
        if simcc_x.ndim != 3 or simcc_y.ndim != 3 or simcc_x.shape[:2] != simcc_y.shape[:2]:
            raise ValueError(f"SimCC outputs must have shapes (N, K, L). got {simcc_x.shape} and {simcc_y.shape}")
        bins: tuple[int, int] = (int(simcc_x.shape[2]), int(simcc_y.shape[2]))
        if bins != (round(self._column_count), round(self._row_count)):
            raise ValueError(
                f"the model returns {bins[0]} column and {bins[1]} row bins, but the input size and simcc_split_ratio "
                + f"of the settings give {self._column_count:g} and {self._row_count:g}."
            )
        peak_x, bin_x = simcc_x.float().max(dim=-1)
        peak_y, bin_y = simcc_y.float().max(dim=-1)
        scores: torch.Tensor = self._parameters.simcc_score_rule.combine(peak_x, peak_y)
        fractions: torch.Tensor = torch.stack(
            (bin_x.float() / self._column_count, bin_y.float() / self._row_count), dim=-1
        )
        return CropKeypoints(fractions=fractions, scores=scores, is_valid=scores > 0.0)
