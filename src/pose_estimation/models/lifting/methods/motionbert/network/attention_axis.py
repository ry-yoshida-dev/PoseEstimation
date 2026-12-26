from enum import Enum


class AttentionAxis(Enum):
    """
    Axis of a DSTformer attention layer.

    Axis a DSTformer attention layer attends along: ``st_mode`` ``"spatial"`` and ``"temporal"`` of MotionBERT's
    ``Attention``, the two modes its ``Block`` uses.

    Attributes
    ----------
    SPATIAL : str
        Among the joints of one frame.
    TEMPORAL : str
        Among the frames of one joint.
    """

    SPATIAL = "spatial"
    TEMPORAL = "temporal"
