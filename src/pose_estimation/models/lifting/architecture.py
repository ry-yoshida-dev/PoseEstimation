import math
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class MotionBertArchitecture:
    """
    Size of the MotionBERT network a checkpoint holds, the ``architecture`` section of its parameters.

    The fields of MotionBERT's ``configs/pose3d/*.yaml``.

    Attributes
    ----------
    dim_feat : int
        Feature width: 512 for MotionBERT (``MB_ft_h36m.yaml``), 256 for MotionBERT-Lite
        (``MB_ft_h36m_global_lite.yaml``).
    dim_rep : int
        Width of the motion representation, 512.
    depth : int
        Number of block pairs, 5.
    num_heads : int
        Attention heads, 8.
    mlp_ratio : float
        Hidden width of the perceptrons relative to ``dim_feat``: 2 for MotionBERT, 4 for MotionBERT-Lite.
    max_length : int
        Most frames per model call (``maxlen``), 243.

    Raises
    ------
    ValueError
        If a size is not positive and finite, ``mlp_ratio`` leaves no hidden unit, or ``dim_feat`` is not a multiple of
        ``num_heads``.
    """

    dim_feat: int = 512
    dim_rep: int = 512
    depth: int = 5
    num_heads: int = 8
    mlp_ratio: float = 2.0
    max_length: int = 243

    def __post_init__(self) -> None:
        values: tuple[float, ...] = (
            self.dim_feat,
            self.dim_rep,
            self.depth,
            self.num_heads,
            self.mlp_ratio,
            self.max_length,
        )
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError(f"architecture sizes must be positive and finite. got {self}")
        if self.dim_feat * self.mlp_ratio < 1.0:
            raise ValueError(f"mlp_ratio must give at least one hidden unit. got {self.mlp_ratio} of {self.dim_feat}")
        if self.dim_feat % self.num_heads:
            raise ValueError(f"dim_feat must be a multiple of num_heads. got {self.dim_feat} and {self.num_heads}")
