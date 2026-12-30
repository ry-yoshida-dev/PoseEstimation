from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping

import torch
from image_tools import CropAlignment

from ..crop_keypoints import CropKeypoints


class KeypointDecoder(ABC):
    """
    Turns the raw output of a top-down model into keypoint coordinates; ViTPose, RTMPose and RTMW3D have one each.

    Decoders work on tensors on the device the model ran on, so one decoder serves the NumPy and the tensor APIs of
    the estimators and decoding needs no copy to the host.

    Parameters
    ----------
    input_alignment : CropAlignment
        How input pixels align with the crop region, which the model learned and the decoder inverts: the crops of this
        decoder must be sampled with it.
    """

    def __init__(self, input_alignment: CropAlignment) -> None:
        self.input_alignment: CropAlignment = input_alignment

    @property
    @abstractmethod
    def output_names(self) -> tuple[str, ...]:
        """
        Names of the model outputs the decoder reads, in the order the model returns them.

        Returns
        -------
        tuple[str, ...]
            Output names.
        """

    @property
    def is_depth_decoded(self) -> bool:
        """
        Whether the keypoints have depths.

        Returns
        -------
        bool
            False unless a decoder says otherwise.
        """
        return False

    @abstractmethod
    def unflip(self, outputs: Mapping[str, torch.Tensor], flip_indices: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Turn the outputs for horizontally flipped crops into outputs for the original crops.

        Parameters
        ----------
        outputs : Mapping[str, torch.Tensor]
            Outputs for flipped inputs, keyed by :attr:`output_names`.
        flip_indices : torch.Tensor
            ``int64`` index of each keypoint's mirror image in the layout, on the device of the outputs.

        Returns
        -------
        dict[str, torch.Tensor]
            Outputs aligned with the original crops, to be averaged with theirs.
        """

    @abstractmethod
    def decode(self, outputs: Mapping[str, torch.Tensor]) -> CropKeypoints:
        """
        Locate keypoints in model outputs.

        Parameters
        ----------
        outputs : Mapping[str, torch.Tensor]
            Outputs keyed by :attr:`output_names`, N crops each.

        Returns
        -------
        CropKeypoints
            Keypoints of the N crops.
        """

    def average_flipped(
        self,
        outputs: Mapping[str, torch.Tensor],
        flipped_outputs: Mapping[str, torch.Tensor],
        flip_indices: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Average the outputs of crops with those of their mirror images, mmpose's flip test.

        Parameters
        ----------
        outputs : Mapping[str, torch.Tensor]
            Outputs for the crops.
        flipped_outputs : Mapping[str, torch.Tensor]
            Outputs for the horizontally flipped crops.
        flip_indices : torch.Tensor
            ``int64`` index of each keypoint's mirror image in the layout, on the device of the outputs.

        Returns
        -------
        dict[str, torch.Tensor]
            ``(outputs + unflip(flipped_outputs)) * 0.5`` for every output.
        """
        unflipped: dict[str, torch.Tensor] = self.unflip(flipped_outputs, flip_indices)
        return {name: (outputs[name] + unflipped[name]) * 0.5 for name in self.output_names}
