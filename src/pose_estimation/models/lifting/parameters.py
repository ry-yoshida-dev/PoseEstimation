from dataclasses import dataclass, field

from .architecture import MotionBertArchitecture
from .normalization import MotionBertNormalization


@dataclass(frozen=True, kw_only=True)
class MotionBertParameters:
    """
    Parameters of MotionBERT: the ``parameters`` section of ``LifterSettings``.

    The fields of MotionBERT's ``configs/pose3d/*.yaml`` and ``infer_wild.py`` that decide how a checkpoint runs.

    Attributes
    ----------
    architecture : MotionBertArchitecture
        Shape of the network, which must match the checkpoint.
    normalization : MotionBertNormalization
        Normalization of the 2D input and scale of the 3D output.
    is_flip_test : bool
        Whether each clip is also lifted mirrored (``flip``), True in MotionBERT's configs.
    is_root_relative : bool
        Whether the root joint is set to the origin (``rootrel``): True for MotionBERT, False for MotionBERT-Lite.
    clip_length : int
        Frames per model call (``clip_len``), at most ``architecture.max_length``.

    Raises
    ------
    ValueError
        If ``clip_length`` does not lie in ``[1, architecture.max_length]``.
    """

    architecture: MotionBertArchitecture = field(default_factory=MotionBertArchitecture)
    normalization: MotionBertNormalization = MotionBertNormalization.BOUNDING_SQUARE
    is_flip_test: bool = True
    is_root_relative: bool = True
    clip_length: int = 243

    def __post_init__(self) -> None:
        if not 0 < self.clip_length <= self.architecture.max_length:
            raise ValueError(f"clip_length must lie in [1, {self.architecture.max_length}]. got {self.clip_length}")
