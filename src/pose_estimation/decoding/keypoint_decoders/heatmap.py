from __future__ import annotations

from collections.abc import Mapping

import torch

from ..crop_keypoints import CropKeypoints
from ..gaussian_blur import GaussianBlur
from ..heatmap_refinement import HeatmapRefinement
from ..keypoint_decoder import KeypointDecoder
from ..taylor_refinement import TaylorRefinement


class HeatmapKeypointDecoder(KeypointDecoder):
    """
    Decoder of unbiased (UDP) Gaussian heatmaps, the output of ViTPose and ViTPose++.

    The maximum of each heatmap (mmpose ``get_heatmap_maximum``, transformers ``get_keypoint_predictions``) is refined
    by ``refinement`` and mapped to the crop as ``x / (W_heatmap - 1)``, the unbiased mapping of mmpose's
    ``UDPHeatmap.decode`` and transformers' ``transform_preds``.

    Parameters
    ----------
    refinement : HeatmapRefinement
        Sub-pixel refinement.
    kernel_size : int
        Odd Gaussian kernel size of the DARK variants, 11 for ViTPose (``modulate_kernel=11``, ``blur_kernel_size``
        default of ``UDPHeatmap``, ``kernel_size`` default of transformers' ``post_process_pose_estimation``).
    is_shifting_flipped : bool
        Whether flipped heatmaps move one pixel right after mirroring, mmpose's ``shift_heatmap`` for biased heatmaps.
        Unbiased heatmaps need no shift (ViTPose ``test_cfg`` ``shift_heatmap=False``, transformers ``flip_back``).
    output_name : str
        Name of the heatmap output.

    Raises
    ------
    ValueError
        If ``kernel_size`` is not a positive odd integer.
    """

    def __init__(
        self,
        refinement: HeatmapRefinement = HeatmapRefinement.DARK_LEGACY,
        kernel_size: int = 11,
        is_shifting_flipped: bool = False,
        output_name: str = "heatmaps",
    ) -> None:
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer. got {kernel_size}")
        self.refinement: HeatmapRefinement = refinement
        self.kernel_size: int = kernel_size
        self.is_shifting_flipped: bool = is_shifting_flipped
        self.output_name: str = output_name
        self._blur: GaussianBlur | None = refinement.blur(kernel_size)

    @property
    def output_names(self) -> tuple[str, ...]:
        """
        Names of the graph outputs the decoder reads.

        Returns
        -------
        tuple[str, ...]
            Output names, in the order the decoder reads them.
        """
        return (self.output_name,)

    def unflip(self, outputs: Mapping[str, torch.Tensor], flip_indices: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Mirror heatmaps back, as mmpose's ``flip_heatmaps`` with ``flip_mode='heatmap'`` does.

        Parameters
        ----------
        outputs : Mapping[str, torch.Tensor]
            Heatmaps for flipped inputs, shape (N, K, H, W).
        flip_indices : torch.Tensor
            ``int64`` index of each keypoint's mirror image, on the device of the heatmaps.

        Returns
        -------
        dict[str, torch.Tensor]
            Heatmaps aligned with the original crops.
        """
        heatmaps: torch.Tensor = outputs[self.output_name].index_select(1, flip_indices).flip(-1)
        if self.is_shifting_flipped:
            heatmaps = torch.cat((heatmaps[..., :1], heatmaps[..., :-1]), dim=-1)
        return {self.output_name: heatmaps}

    def decode(self, outputs: Mapping[str, torch.Tensor]) -> CropKeypoints:
        """
        Locate keypoints at the refined heatmap maxima.

        Parameters
        ----------
        outputs : Mapping[str, torch.Tensor]
            Heatmaps of shape (N, K, H, W).

        Returns
        -------
        CropKeypoints
            Keypoints as fractions of the crop, scored by the unsmoothed maxima; keypoints whose maximum is not
            positive are invalid.

        Raises
        ------
        ValueError
            If the heatmaps are not 4-dimensional or smaller than 2 x 2.
        """
        heatmaps: torch.Tensor = outputs[self.output_name].float()
        if heatmaps.ndim != 4 or heatmaps.shape[2] < 2 or heatmaps.shape[3] < 2:
            raise ValueError(f"heatmaps must have shape (N, K, H, W) with H, W >= 2. got {tuple(heatmaps.shape)}")
        height: int = int(heatmaps.shape[2])
        width: int = int(heatmaps.shape[3])
        scores, flat = heatmaps.flatten(2).max(dim=-1)
        locations: torch.Tensor = torch.stack((flat % width, torch.div(flat, width, rounding_mode="floor")), dim=-1)
        locations = locations.float()
        is_valid: torch.Tensor = scores > 0.0
        if self._blur is not None:
            smoothed: torch.Tensor = self.refinement.smooth(heatmaps, self._blur)
            locations = TaylorRefinement.refine(locations, smoothed, is_valid)
        fractions: torch.Tensor = torch.stack(
            (locations[..., 0] / (width - 1), locations[..., 1] / (height - 1)), dim=-1
        )
        return CropKeypoints(fractions=fractions, scores=scores, is_valid=is_valid)
