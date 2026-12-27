from __future__ import annotations

from dataclasses import dataclass

from .....input_sampling import InputAlignment
from .expert import VitPoseExpert


@dataclass(frozen=True, kw_only=True)
class VitPoseParameters:
    """
    Parameters of ViTPose and ViTPose++: the ``parameters`` section of ``TopDownSettings`` with ``backend: vitpose``.

    The checkpoint is loaded with transformers from safetensors and run with PyTorch, or exported once by
    ``VitPoseExporter`` and run with ONNX Runtime or Triton.

    Attributes
    ----------
    config_path : str | None
        ``config.json`` of local weights; None for catalog weights, which bring their own. Exports do not read it.
    expert : VitPoseExpert
        Expert of ViTPose++ checkpoints, whose dataset's layout must be the layout of the settings; single-expert
        checkpoints are COCO models.
    dark_kernel_size : int | None
        Odd size of the kernel DARK smooths heatmaps with to locate keypoints between heatmap pixels, as the ViTPose
        paper was evaluated: 11 for heatmaps trained with sigma 2. None takes the highest pixel, which rounds
        keypoints to a grid of four input pixels.
    input_alignment : InputAlignment
        How input pixels align with the crop region: ``unbiased``, as ViTPose is trained. Another value than the
        trained one shifts keypoints by a fraction of an input pixel.

    Raises
    ------
    ValueError
        If ``config_path`` is blank or ``dark_kernel_size`` is not a positive odd integer.
    """

    config_path: str | None = None
    expert: VitPoseExpert = VitPoseExpert.COCO
    dark_kernel_size: int | None = 11
    input_alignment: InputAlignment = InputAlignment.UNBIASED

    def __post_init__(self) -> None:
        if self.config_path is not None and not self.config_path.strip():
            raise ValueError("config_path must not be blank.")
        if self.dark_kernel_size is not None and (self.dark_kernel_size <= 0 or self.dark_kernel_size % 2 == 0):
            raise ValueError(f"dark_kernel_size must be a positive odd integer. got {self.dark_kernel_size}")
