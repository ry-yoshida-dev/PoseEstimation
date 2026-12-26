from __future__ import annotations

from collections.abc import Mapping

import torch

from ...crop_keypoints import CropKeypoints
from ...keypoint_decoder import KeypointDecoder
from .dark_refinement import DarkRefinement
from .heatmap_refinement import HeatmapRefinement


class HeatmapKeypointDecoder(KeypointDecoder):
    """
    Turns ViTPose's heatmaps, one per keypoint, into keypoint coordinates and confidences.

    The maximum of each heatmap (mmpose ``get_heatmap_maximum``, transformers ``get_keypoint_predictions``) is refined
    by ``refinement`` and mapped to the crop as ``x / (W_heatmap - 1)``, the unbiased mapping of mmpose's
    ``UDPHeatmap.decode`` and transformers' ``transform_preds``.

    Parameters
    ----------
    refinement : HeatmapRefinement
        Whether keypoints are located between heatmap pixels.
    kernel_size : int
        Odd size of the kernel DARK smooths heatmaps with, 11 for ViTPose (``modulate_kernel=11``).
    output_name : str
        Name of the heatmap output.

    Raises
    ------
    ValueError
        If ``kernel_size`` is not a positive odd integer.
    """

    def __init__(
        self,
        refinement: HeatmapRefinement = HeatmapRefinement.DARK,
        kernel_size: int = 11,
        output_name: str = "heatmaps",
    ) -> None:
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer. got {kernel_size}")
        self.refinement: HeatmapRefinement = refinement
        self.kernel_size: int = kernel_size
        self.output_name: str = output_name
        self._dark: DarkRefinement | None = None
        match refinement:
            case HeatmapRefinement.NONE:
                pass
            case HeatmapRefinement.DARK:
                self._dark = DarkRefinement(kernel_size)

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
        return {self.output_name: outputs[self.output_name].index_select(1, flip_indices).flip(-1)}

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
        if self._dark is not None:
            locations = self._dark.refine(locations, heatmaps, is_valid)
        fractions: torch.Tensor = torch.stack(
            (locations[..., 0] / (width - 1), locations[..., 1] / (height - 1)), dim=-1
        )
        return CropKeypoints(fractions=fractions, scores=scores, is_valid=is_valid)
