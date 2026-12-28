from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import safetensors.torch
import torch
from transformers import VitPoseBackboneConfig, VitPoseConfig, VitPoseForPoseEstimation


class VitPoseNetwork(torch.nn.Module):
    """
    Runs ViTPose with transformers, from normalized person crops to one heatmap per keypoint.

    ViTPose++ checkpoints hold mixture-of-experts layers, one expert per training dataset; ``dataset_index`` selects
    one, 0 being COCO (transformers ``VitPoseForPoseEstimation``, ``dataset_index``, ``VitPoseExpert`` here).

    Parameters
    ----------
    model : VitPoseForPoseEstimation
        Loaded model.
    dataset_index : int
        Expert of ViTPose++ checkpoints; ignored by single-expert checkpoints.

    Raises
    ------
    TypeError
        If the model's backbone is not a ViTPose backbone.
    ValueError
        If ``dataset_index`` is not an expert of the checkpoint.
    """

    INPUT_NAME: ClassVar[str] = "pixel_values"

    def __init__(self, model: VitPoseForPoseEstimation, dataset_index: int = 0) -> None:
        super().__init__()
        if not isinstance(model.config.backbone_config, VitPoseBackboneConfig):
            raise TypeError("the model must have a ViTPose backbone configuration.")
        self._backbone: VitPoseBackboneConfig = model.config.backbone_config
        experts: int = self._backbone.num_experts
        if not 0 <= dataset_index < experts:
            raise ValueError(f"dataset_index must lie in [0, {experts}). got {dataset_index}")
        self.model: VitPoseForPoseEstimation = model
        self.dataset_index: int | None = dataset_index if experts > 1 else None

    @classmethod
    def load(cls, weights_path: Path, config_path: Path, dataset_index: int = 0) -> VitPoseNetwork:
        """
        Build the model from a ``config.json`` and load its safetensors weights, strictly.

        Parameters
        ----------
        weights_path : Path
            ``model.safetensors`` of a transformers ViTPose checkpoint.
        config_path : Path
            Its ``config.json``.
        dataset_index : int
            Expert of ViTPose++ checkpoints.

        Returns
        -------
        VitPoseNetwork
            The network on the CPU in evaluation mode.

        Raises
        ------
        RuntimeError
            If the weights do not match the configuration's architecture.
        """
        config: VitPoseConfig = VitPoseConfig.from_json_file(str(config_path))
        model: VitPoseForPoseEstimation = VitPoseForPoseEstimation(config)
        model.load_state_dict(safetensors.torch.load_file(str(weights_path), device="cpu"), strict=True)
        return cls(model.eval(), dataset_index)

    @property
    def keypoint_count(self) -> int:
        """
        Number of keypoints the head predicts.

        Returns
        -------
        int
            ``config.num_labels``.

        Raises
        ------
        ValueError
            If the checkpoint config does not define ``num_labels``.
        """
        count: int | None = self.model.config.num_labels
        if count is None:
            raise ValueError("the checkpoint config does not define num_labels.")
        return count

    @property
    def input_size(self) -> tuple[int, int]:
        """
        Size of the crops the backbone has position embeddings for, the only one it takes.

        Returns
        -------
        tuple[int, int]
            (width, height), from ``image_size`` of the backbone's configuration.
        """
        size: int | list[int] | tuple[int, ...] = self._backbone.image_size
        if isinstance(size, int):
            return size, size
        height, width = size
        return width, height

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Predict heatmaps.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Normalized RGB crops of shape (N, 3, H, W).

        Returns
        -------
        torch.Tensor
            Heatmaps of shape (N, K, H / 4, W / 4).
        """
        dataset_index: torch.Tensor | None = (
            None
            if self.dataset_index is None
            else torch.full((pixel_values.shape[0],), self.dataset_index, dtype=torch.int64, device=pixel_values.device)
        )
        heatmaps: torch.Tensor = self.model(pixel_values=pixel_values, dataset_index=dataset_index).heatmaps
        return heatmaps
