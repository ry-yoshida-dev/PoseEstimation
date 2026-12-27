from enum import Enum


class BlockOrder(Enum):
    """
    Whether a block of the MotionBERT network looks at joints or at frames first.

    Order of the spatial and temporal halves of a DSTformer block: ``st_mode`` ``"stage_st"`` and ``"stage_ts"`` of
    MotionBERT's ``Block``, the two streams DSTformer fuses.

    Attributes
    ----------
    SPATIAL_TEMPORAL : str
        Spatial attention and perceptron, then temporal ones.
    TEMPORAL_SPATIAL : str
        Temporal attention and perceptron, then spatial ones.
    """

    SPATIAL_TEMPORAL = "spatial_temporal"
    TEMPORAL_SPATIAL = "temporal_spatial"
