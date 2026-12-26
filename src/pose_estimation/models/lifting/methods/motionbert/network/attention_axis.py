from enum import Enum


class AttentionAxis(Enum):
    """
    Whether a MotionBERT attention layer relates the joints of a frame or the frames of a joint.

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
