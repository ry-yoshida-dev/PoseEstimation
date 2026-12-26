from enum import Enum


class LiftingNormalization(Enum):
    """
    Normalization of 2D keypoints before lifting.

    How 2D keypoints are normalized before lifting, and so the scale of the 3D output: the two modes of MotionBERT's
    ``infer_wild.py``.

    Attributes
    ----------
    BOUNDING_SQUARE : str
        ``crop_scale`` (``lib/utils/utils_data.py``): the square around all keypoints of the track with non-zero
        confidence over every frame maps to ``[-1, 1]``. The 3D output is in those normalized units, so a person's
        size is lost; the default of ``infer_wild.py``.
    IMAGE : str
        ``--pixel``: coordinates relative to the image center divided by half the shorter image side; the output is
        scaled back, so x and y align with image pixels and z is in pixels of the same scale.
    """

    BOUNDING_SQUARE = "bounding_square"
    IMAGE = "image"
